"""
OpenRouter's asynchronous video API (`/api/v1/videos`) behind the OpenAI `/v1/videos` routes.

A job is billed when it completes and its price is only known then, so the create call costs 0 and the
completed status read carries `usage.cost`, which the proxy charges once per video id. A failed job that
OpenRouter still bills is not charged to the caller.

Docs: https://openrouter.ai/docs/guides/overview/multimodal/video-generation
"""

import time
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NoReturn

import httpx
from httpx._types import RequestFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.videos.async_task_utils import (
    input_reference_url,
    polled_video_models,
    routed_video_models,
)
from litellm.llms.openai.videos.transformation import OpenAIVideoConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.main import VideoCreateOptionalRequestParams, VideoObject
from litellm.types.videos.utils import encode_video_id_with_provider

from ..common_utils import OpenRouterException, OpenRouterModelInfo

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

# `previous_job_id` is left out on purpose: every caller shares one OpenRouter key, so it would let one
# caller extend another caller's video.
_CREATE_FIELDS: Final = frozenset(
    {
        "duration",
        "resolution",
        "aspect_ratio",
        "size",
        "frame_images",
        "input_references",
        "generate_audio",
        "seed",
        "task",
        "provider",
        "user",
    }
)
_NOT_BODY_FIELDS: Final = frozenset({"model", "prompt", "extra_headers", "extra_query", "extra_body", "drop_params"})
_STATUS_MAP: Final = MappingProxyType(
    {
        "pending": "queued",
        "in_progress": "in_progress",
        "completed": "completed",
        "failed": "failed",
        "cancelled": "failed",
        "expired": "failed",
    }
)


class _JobUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    cost: float | None = None


class _Job(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    status: str
    error: object = None
    progress: float | None = None
    expires_at: int | None = None
    usage: _JobUsage | None = None


def _parse_job(raw_response: httpx.Response) -> _Job:
    try:
        job: Final = _Job.model_validate_json(raw_response.content)
    except ValidationError as e:
        raise OpenRouterException(
            status_code=502, message=f"Unexpected OpenRouter video response: {raw_response.text}", headers={}
        ) from e
    if job.status not in _STATUS_MAP:
        raise OpenRouterException(
            status_code=502, message=f"OpenRouter returned unknown video status {job.status!r}", headers={}
        )
    return job


def _job_error(job: _Job) -> dict[str, object] | None:  # mutable-ok: VideoObject.error is a plain dict field
    if _STATUS_MAP[job.status] != "failed":
        return None
    return {"code": job.status, "message": str(job.error) if job.error else f"Video generation {job.status}"}


def _whole_seconds(seconds: object, model: str) -> int:
    try:
        return int(str(seconds))
    except ValueError as e:
        raise BadRequestError(
            message=f"Invalid seconds {seconds!r}: expected a whole number", model=model, llm_provider="openrouter"
        ) from e


def _unsupported(operation: str) -> NoReturn:
    raise UnsupportedParamsError(message=f"OpenRouter does not support video {operation}", llm_provider="openrouter")


class OpenRouterVideoConfig(OpenAIVideoConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: inherited contract
        return ["model", "prompt", "input_reference", "seconds", "extra_headers", *sorted(_CREATE_FIELDS)]

    def map_openai_params(
        self,
        video_create_optional_params: VideoCreateOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: inherited contract, extra_body is merged into it
        params: Final = {key: value for key, value in video_create_optional_params.items() if value is not None}
        seconds: Final = params.pop("seconds", None)
        reference: Final = params.pop("input_reference", None)
        if seconds is not None and "duration" not in params:
            params["duration"] = _whole_seconds(seconds, model)
        if reference is not None:
            if "input_references" in params:
                raise UnsupportedParamsError(
                    message="input_references cannot be combined with input_reference",
                    model=model,
                    llm_provider="openrouter",
                )
            params["input_references"] = [{"type": "image_url", "image_url": {"url": input_reference_url(reference)}}]
        return params

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: inherited contract
        model: str,
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> dict[str, str]:  # mutable-ok: inherited contract
        key: Final = OpenRouterModelInfo.get_api_key(api_key or (litellm_params.api_key if litellm_params else None))
        if key is None:
            raise OpenRouterException(status_code=401, message="Missing OpenRouter API key", headers={})
        return {**headers, "Authorization": f"Bearer {key}"}

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: inherited contract
    ) -> str:
        return join_api_base(OpenRouterModelInfo.get_api_base(api_base), "videos")

    def use_multipart_form_data(self) -> bool:
        return False

    def transform_video_create_request(
        self,
        model: str,
        prompt: str,
        api_base: str,
        video_create_optional_request_params: dict[str, object],  # mutable-ok: inherited contract
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: inherited contract
    ) -> tuple[dict[str, object], RequestFiles, str]:  # mutable-ok: inherited contract
        fields: Final[Mapping[str, object]] = {
            key: value
            for key, value in video_create_optional_request_params.items()
            if key not in _NOT_BODY_FIELDS and value is not None
        }
        unknown: Final = sorted(fields.keys() - _CREATE_FIELDS)
        if unknown and litellm_params.get("drop_params") is not True:
            raise UnsupportedParamsError(
                message=f"OpenRouter video generation does not support {', '.join(unknown)} through this proxy",
                model=model,
                llm_provider="openrouter",
            )
        body: Final = {key: value for key, value in fields.items() if key in _CREATE_FIELDS}
        return {"model": OpenRouterModelInfo.get_base_model(model), "prompt": prompt, **body}, [], api_base

    def transform_video_create_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,  # mutable-ok: inherited contract
    ) -> VideoObject:
        job: Final = _parse_job(raw_response)
        requested_model, served_model = routed_video_models(logging_obj) or (model, None)
        duration: Final = (request_data or {}).get("duration")
        return VideoObject(
            id=encode_video_id_with_provider(
                job.id, custom_llm_provider or "openrouter", requested_model, served_model
            ),
            object="video",
            status=_STATUS_MAP[job.status],
            created_at=int(time.time()),
            error=_job_error(job),
            model=model,
            seconds=None if duration is None else str(duration),
            usage={"provider_reported_cost_usd": 0.0},
        )

    def transform_video_status_retrieve_response(
        self,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
        custom_llm_provider: str | None = None,
        client: "HTTPHandler | None" = None,
    ) -> VideoObject:
        job: Final = _parse_job(raw_response)
        model, served_model = polled_video_models(logging_obj)
        completed: Final = job.status == "completed"
        cost: Final = (job.usage.cost if completed and job.usage else None) or 0.0
        video: Final = VideoObject(
            id=encode_video_id_with_provider(job.id, custom_llm_provider or "openrouter", model, served_model),
            object="video",
            status=_STATUS_MAP[job.status],
            progress=100 if completed else None if job.progress is None else int(job.progress),
            expires_at=job.expires_at,
            error=_job_error(job),
            usage={"provider_reported_cost_usd": cost} if completed else None,
        )
        video.hidden_params = {"response_cost": cost}
        return video

    def transform_video_content_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: inherited contract
        variant: str | None = None,
    ) -> tuple[str, dict[str, object]]:  # mutable-ok: inherited contract
        if variant not in (None, "video"):
            _unsupported(f"variant {variant!r}")
        return super().transform_video_content_request(video_id, api_base, litellm_params, headers)

    def transform_video_remix_request(self, *args: object, **kwargs: object) -> NoReturn:
        _unsupported("remix")

    def transform_video_list_request(self, *args: object, **kwargs: object) -> NoReturn:
        """The shared key would list every caller's jobs; OpenRouter has no list route anyway."""
        _unsupported("listing")

    def transform_video_delete_request(self, *args: object, **kwargs: object) -> NoReturn:
        _unsupported("deletion")

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | httpx.Headers,  # mutable-ok: inherited contract
    ) -> BaseLLMException:
        return OpenRouterException(message=error_message, status_code=status_code, headers=headers)
