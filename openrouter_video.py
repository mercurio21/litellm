"""OpenRouter's video API behind /v1/videos, as a LiteLLM plugin: no upstream file is patched.

LiteLLM has no OpenRouter video provider, so config.yaml registers `video_config` in `custom_provider_map`.
The name of a built-in provider cannot be taken over, hence deployments are `openrouter_video/<OpenRouter model id>`.

`proxy_handler_instance` (a callback) adds what an agent needs around it:
- GET /v1/videos/models: OpenRouter's catalog narrowed to the models the key may use, under the router's names;
- inline (`data:`) reference clips are published under /media/video-references/<random name> for TTL seconds,
  because OpenRouter takes most clips only as public https URLs.

Docs: https://openrouter.ai/docs/guides/overview/multimodal/video-generation
"""

import asyncio
import base64
import binascii
import re
import secrets
import tempfile
import time
from pathlib import Path

import httpx
from fastapi import Depends, HTTPException
from fastapi.responses import FileResponse

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.pricing_bridge import adjusted_cost
from litellm.exceptions import UnsupportedParamsError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.videos.async_task_utils import input_reference_url, polled_video_models, routed_video_models
from litellm.llms.openai.videos.transformation import OpenAIVideoConfig
from litellm.llms.openrouter.common_utils import OpenRouterException, OpenRouterModelInfo
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import encode_video_id_with_provider

PROVIDER = "openrouter_video"

# `previous_job_id` is left out on purpose: all callers share one OpenRouter key, so it would let one caller
# extend another caller's video.
FIELDS = {
    "duration", "resolution", "aspect_ratio", "size", "frame_images", "input_references", "generate_audio", "seed",
    "task", "provider", "user",
}  # fmt: skip
STATUS = {
    "pending": "queued", "in_progress": "in_progress", "completed": "completed",
    "failed": "failed", "cancelled": "failed", "expired": "failed",
}  # fmt: skip


class OpenRouterVideoConfig(OpenAIVideoConfig):
    """The job is billed on completion, so create costs 0 and the completed status carries OpenRouter's price.

    LiteLLM records `response_cost` as is, so `cost_margin_config` is applied here; usage keeps OpenRouter's own price.
    """

    def get_supported_openai_params(self, model):
        return ["model", "prompt", "input_reference", "seconds", "extra_headers", *sorted(FIELDS)]

    def map_openai_params(self, video_create_optional_params, model, drop_params):
        params = {k: v for k, v in video_create_optional_params.items() if v is not None}
        if "seconds" in params:
            params.setdefault("duration", int(params.pop("seconds")))
        if "input_reference" in params:
            image = {"type": "image_url", "image_url": {"url": input_reference_url(params.pop("input_reference"))}}
            params["input_references"] = [*params.get("input_references", []), image]
        return params

    def validate_environment(self, headers, model, api_key=None, litellm_params=None):
        key = OpenRouterModelInfo.get_api_key(api_key or (litellm_params.api_key if litellm_params else None))
        if not key:
            raise OpenRouterException(status_code=401, message="Missing OpenRouter API key", headers={})
        return {**headers, "Authorization": f"Bearer {key}"}

    def get_complete_url(self, model, api_base, litellm_params):
        return join_api_base(OpenRouterModelInfo.get_api_base(api_base), "videos")

    def use_multipart_form_data(self):
        return False

    def transform_video_create_request(
        self, model, prompt, api_base, video_create_optional_request_params, litellm_params, headers
    ):
        fields = {k: v for k, v in video_create_optional_request_params.items() if k in FIELDS and v is not None}
        return {"model": model.removeprefix(f"{PROVIDER}/"), "prompt": prompt, **fields}, [], api_base

    def transform_video_create_response(
        self, model, raw_response, logging_obj, custom_llm_provider=None, request_data=None
    ):
        return self._video(raw_response, *(routed_video_models(logging_obj) or (model, None)))

    def transform_video_status_retrieve_response(
        self, raw_response, logging_obj, custom_llm_provider=None, client=None
    ):
        return self._video(raw_response, *polled_video_models(logging_obj))

    def _video(self, raw_response, model, served_model):
        try:
            job = raw_response.json()
            job_id, status = job["id"], STATUS[job["status"]]
        except (ValueError, KeyError, TypeError) as e:
            message = f"Unexpected OpenRouter video response: {raw_response.text}"
            raise OpenRouterException(status_code=502, message=message, headers={}) from e
        cost = float((job.get("usage") or {}).get("cost") or 0) if status == "completed" else 0.0
        error = {"code": job["status"], "message": str(job.get("error") or f"Video generation {job['status']}")}
        video = VideoObject(
            id=encode_video_id_with_provider(job_id, PROVIDER, model, served_model),
            object="video",
            status=status,
            created_at=int(time.time()),
            model=model,
            error=error if status == "failed" else None,
            usage={"provider_reported_cost_usd": cost},
        )
        video.hidden_params = {"response_cost": adjusted_cost(cost, PROVIDER, model).cost}
        return video

    def _unsupported(self, *args, **kwargs):
        """OpenRouter has no such routes, and a list would show every caller's jobs under the shared key."""
        raise UnsupportedParamsError(message="OpenRouter does not support this video operation", llm_provider=PROVIDER)

    transform_video_remix_request = transform_video_list_request = transform_video_delete_request = _unsupported
    transform_video_edit_request = transform_video_extension_request = _unsupported
    transform_video_create_character_request = transform_video_get_character_request = _unsupported

    def get_error_class(self, error_message, status_code, headers):
        return OpenRouterException(message=error_message, status_code=status_code, headers=headers)


video_config = OpenRouterVideoConfig()


# --- inline reference clips -------------------------------------------------------------------------------------------

MEDIA_ROUTE = "/media/video-references"
MEDIA_TYPES = {"mp4": "video/mp4", "webm": "video/webm", "mov": "video/quicktime"}
MEDIA_NAME = re.compile(rf"[0-9a-f]{{64}}\.({'|'.join(MEDIA_TYPES)})")
TTL = 2 * 3600
MAX_FILE = 50 * 1024 * 1024
MAX_STORED = 1024 * 1024 * 1024


def media_dir() -> Path:
    path = Path(tempfile.gettempdir()) / "litellm-video-references"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def drop_expired() -> None:
    for path in media_dir().iterdir():
        if path.stat().st_mtime < time.time() - TTL:
            path.unlink(missing_ok=True)


def store_clip(data_url: str) -> str:
    header, _, encoded = data_url.partition(",")
    ext = next((e for e, media_type in MEDIA_TYPES.items() if header.lower() == f"data:{media_type};base64"), None)
    if ext is None:
        raise HTTPException(400, f"An inline video reference must be base64 {', '.join(MEDIA_TYPES.values())}")
    if len(encoded) > MAX_FILE * 4 // 3 + 4:
        raise HTTPException(413, f"An inline video reference may be at most {MAX_FILE >> 20} MB")
    try:
        content = base64.b64decode(encoded, validate=True)
    except binascii.Error as e:
        raise HTTPException(400, "An inline video reference is not valid base64") from e
    drop_expired()
    if sum(p.stat().st_size for p in media_dir().iterdir()) + len(content) > MAX_STORED:
        raise HTTPException(503, "Too many video references are stored right now, retry later")
    name = f"{secrets.token_hex(32)}.{ext}"
    (media_dir() / name).write_bytes(content)
    return name


async def publish_clips(references: list, base_url: str | None) -> list:
    """The same references with inline clips replaced by public URLs."""
    published = []
    for ref in references:
        clip = ref.get("video_url") if isinstance(ref, dict) else None
        url = clip.get("url") if isinstance(clip, dict) else None
        if isinstance(url, str) and url[:5].lower() == "data:":
            if not base_url:
                raise HTTPException(400, "Inline video references need PROXY_BASE_URL on the router")
            name = await asyncio.to_thread(store_clip, url)
            asyncio.get_running_loop().call_later(TTL + 1, drop_expired)
            ref = {"type": "video_url", "video_url": {"url": f"{base_url.rstrip('/')}{MEDIA_ROUTE}/{name}"}}
        published.append(ref)
    return published


async def reference_clip(name: str):
    """Public on purpose: OpenRouter downloads the clip without a key. The name is a 256-bit random token."""
    path = media_dir() / name
    if not MEDIA_NAME.fullmatch(name) or not path.is_file() or path.stat().st_mtime < time.time() - TTL:
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type=MEDIA_TYPES[path.suffix[1:]], headers={"Cache-Control": "private, no-store"})


# --- catalog ----------------------------------------------------------------------------------------------------------

CATALOG_TTL = 300
_catalogs: dict[str, tuple[float, dict]] = {}


async def openrouter_catalog(api_base: str) -> dict:
    """OpenRouter's public video catalog by model id."""
    at, entries = _catalogs.get(api_base, (0.0, {}))
    if not entries or time.monotonic() - at > CATALOG_TTL:
        async with httpx.AsyncClient(timeout=10) as client:
            response = (await client.get(join_api_base(api_base, "videos/models"))).raise_for_status()
        entries = {e["id"]: e for e in response.json()["data"]}
        _catalogs[api_base] = (time.monotonic(), entries)
    return entries


async def catalog_for(names, router, team_id) -> list[dict]:
    found = {}
    for name in names:
        for deployment in router.get_model_list(model_name=name, team_id=team_id) or []:
            params = deployment["litellm_params"]
            if params["model"].startswith(f"{PROVIDER}/"):
                entries = await openrouter_catalog(OpenRouterModelInfo.get_api_base(params.get("api_base")))
                entry = entries.get(params["model"].removeprefix(f"{PROVIDER}/"))
                if entry:
                    found[name] = {**entry, "id": name}
    return list(found.values())


class OpenRouterVideo(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type == "avideo_generation" and isinstance(data.get("input_references"), list):
            from litellm.proxy.utils import get_proxy_base_url

            data["input_references"] = await publish_clips(data["input_references"], get_proxy_base_url())
        return data


def _install() -> None:
    from fastapi.routing import APIRoute

    from litellm.proxy import proxy_server as ps
    from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_auth
    from litellm.proxy.utils import get_available_models_for_user

    async def video_models(key: UserAPIKeyAuth = Depends(user_api_key_auth)):
        names = await get_available_models_for_user(
            user_api_key_dict=key, llm_router=ps.llm_router, general_settings=ps.general_settings,
            user_model=ps.user_model, prisma_client=ps.prisma_client, proxy_logging_obj=ps.proxy_logging_obj,
            user_api_key_cache=ps.user_api_key_cache,
        )  # fmt: skip
        try:
            return {"data": await catalog_for(names, ps.llm_router, key.team_id)}
        except httpx.HTTPError as e:
            raise HTTPException(502, "The OpenRouter video catalog is unavailable") from e

    routes = ps.app.router.routes
    if any(getattr(r, "name", "") == "openrouter_video_models" for r in routes):
        return
    # before the built-in /v1/videos/{video_id}, which would take "models" for a video id
    for path in ("/videos/models", "/v1/videos/models"):
        routes.insert(0, APIRoute(path, video_models, methods=["GET"], name="openrouter_video_models"))
    routes.insert(0, APIRoute(f"{MEDIA_ROUTE}/{{name}}", reference_clip, methods=["GET", "HEAD"]))


class _Installed(OpenRouterVideo):
    def __init__(self) -> None:
        super().__init__()
        try:
            _install()
        except Exception:
            verbose_proxy_logger.exception("openrouter_video: route install failed")


proxy_handler_instance = _Installed()
