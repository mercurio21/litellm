"""OpenRouter's video API behind /v1/videos, as a LiteLLM plugin: no upstream file is patched.

LiteLLM has no OpenRouter video provider, so config.yaml registers `video_config` in `custom_provider_map`.
The name of a built-in provider cannot be taken over, hence deployments are `openrouter_video/<OpenRouter model id>`.

`proxy_handler_instance` (a callback) adds what an agent needs around it:
- GET /v1/videos/models: OpenRouter's catalog narrowed to the models the key may use, under the router's names;
- inline (`data:`) reference clips are published under /media/video-references/<random name> for TTL seconds,
  because OpenRouter takes most clips only as public https URLs;
- the most a job can cost is held on the caller's budgets until the job is charged.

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
from litellm.cost.shared.deployment_margin import deployment_margin, parse_margin, with_margin
from litellm.cost.shared.pricing_bridge import adjusted_cost
from litellm.exceptions import BudgetExceededError, UnsupportedParamsError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import canonical_video_id
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.videos.async_task_utils import input_reference_url, polled_video_models, routed_video_models
from litellm.llms.openai.videos.transformation import OpenAIVideoConfig
from litellm.llms.openrouter.common_utils import OpenRouterException, OpenRouterModelInfo
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import decode_video_id_with_provider, encode_video_id_with_provider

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


def billed_cost(cost, model, margin):
    """`cost` with the deployment's own margin, else with the one `cost_margin_config` sets for the provider."""
    return with_margin(cost, margin).cost if margin else adjusted_cost(cost, PROVIDER, model).cost


class OpenRouterVideoConfig(OpenAIVideoConfig):
    """The job is billed on completion, so create costs 0 and the completed status carries OpenRouter's price.

    LiteLLM records `response_cost` as is, so the margin is applied here; usage keeps OpenRouter's own price.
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
        return self._video(raw_response, logging_obj, *(routed_video_models(logging_obj) or (model, None)))

    def transform_video_status_retrieve_response(
        self, raw_response, logging_obj, custom_llm_provider=None, client=None
    ):
        return self._video(raw_response, logging_obj, *polled_video_models(logging_obj))

    def _video(self, raw_response, logging_obj, model, served_model):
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
        margin = deployment_margin(getattr(logging_obj, "litellm_params", None))
        video.hidden_params = {"response_cost": billed_cost(cost, model, margin)}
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


# --- the most a job can cost ------------------------------------------------------------------------------------------

SKU_RESOLUTION = re.compile(r"_(\d+p|[124]k)(?:_hdr)?$")
SKU_IMAGES = {"reference_input_images", "reference_images", "cents_per_image_input"}


DEFAULT_SECONDS, DEFAULT_HEIGHT = 5, 720


def _height(resolution: str) -> int:
    value = resolution.lower()
    return {"1k": 1080, "2k": 1440, "4k": 2160}.get(value) or int(value.removesuffix("p"))


def default_fields(entry: dict, request: dict) -> dict:
    """A short 720p video for what the request leaves open: held at its most expensive, it would need a large balance.

    An `edit` follows its source, so it is left as it is.
    """
    request = {**request, **{k: v for k, v in (request.get("extra_body") or {}).items() if v is not None}}
    fields = {}
    if request.get("task") == "edit":
        return fields
    durations, resolutions = entry.get("supported_durations"), entry.get("supported_resolutions")
    if durations and not (request.get("duration") or request.get("seconds")):
        fields["duration"] = min(durations, key=lambda d: abs(d - DEFAULT_SECONDS))
    if resolutions and not (request.get("resolution") or request.get("size")):
        fields["resolution"] = min(resolutions, key=lambda r: abs(_height(r) - DEFAULT_HEIGHT))
    return fields


class UnpricedVideo(ValueError):
    """The catalog does not bound what this job can cost."""


def max_job_cost(entry: dict, request: dict) -> float:
    """An upper bound, in USD before our margin, of what OpenRouter can charge for `request`.

    Whatever the request leaves open is taken at its most expensive. The length of an input clip is unknown here, so all
    input clips together count as the longest video the model makes. An `edit` keeps the length of its source, so
    its `duration` is not trusted either.
    """
    # LiteLLM lets extra_body override the fields themselves
    request = {**request, **{k: v for k, v in (request.get("extra_body") or {}).items() if v is not None}}
    durations = entry.get("supported_durations") or []
    longest = max(durations, default=0)
    seconds = float(request.get("duration") or request.get("seconds") or 0)
    if not seconds or request.get("task") == "edit":
        seconds = max(seconds, longest)
    if not 0 < seconds < float("inf"):
        raise UnpricedVideo("the length of the video is unknown")

    # `size` may contradict `resolution`, so with it every resolution counts
    resolution = "" if request.get("size") else str(request.get("resolution") or "").lower()
    references = [r for r in request.get("input_references") or [] if isinstance(r, dict)]
    clips = sum(r.get("type") == "video_url" for r in references)
    images = len(references) - clips + len(request.get("frame_images") or []) + bool(request.get("input_reference"))

    output, clip_input, image, minimum = [], [0.0], [0.0], 0.0
    for sku, raw in (entry.get("pricing_skus") or {}).items():
        price = float(raw) / (100 if "cents" in sku else 1)
        size = SKU_RESOLUTION.search(sku)
        if "tokens" in sku or "megapixel" in sku:
            raise UnpricedVideo(f"{sku} is not priced per second")
        if sku == "minimum_cents_per_generation":
            minimum = price
        elif sku in SKU_IMAGES:
            image.append(price)
        elif resolution and size and size.group(1) != resolution:
            continue
        elif "reference" in sku and not (images or clips):
            continue
        elif "input_video_seconds" in sku or "video_input_seconds" in sku:
            clip_input.append(price)
        elif "second" in sku:
            output.append(price)
        else:
            raise UnpricedVideo(f"unknown price {sku}")
    if not output:
        raise UnpricedVideo("no price per second for this resolution")
    total = seconds * max(output) + images * max(image) + (max(longest, seconds) * max(clip_input) if clips else 0.0)
    return max(total, minimum)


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


# --- budget holds -----------------------------------------------------------------------------------------------------
#
# A job is billed when it completes, so without a hold a caller could start any number of jobs on the last cent.
# The most the job can cost is held on every budget the key is under (key, user, team, member, organization) before
# the job is created. The router then polls the job itself, which also bills jobs the caller never polls, and drops
# the hold after the charge. Keys without any budget are not limited and are left alone.
#
# Holds live in the spend counters of this process. After a restart they are rebuilt from the spend logs, where
# HOLD_FIELD marks the jobs that had one.

HOLD_FIELD = "video_reserved_usd"
CREATE_TIMEOUT = 15 * 60  # longer than LiteLLM's own timeout of a create request
JOB_TIMEOUT = 24 * 3600
POLL_INTERVAL, SLOW_POLL_INTERVAL = 30, 300
CHARGE_DELAY = 10  # the charge is recorded in the background after the poll returns
PRICE_POLLS = 10  # how many polls a completed job may come without a price

_creating: dict[str, dict] = {}  # holds of requests whose job does not exist yet, by litellm_call_id
_tasks: set[asyncio.Task] = set()


def _spawn(coroutine) -> None:
    task = asyncio.get_running_loop().create_task(coroutine)
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


async def job_price_limit(data: dict, router, team_id) -> float | None:
    """The most the job can cost the caller, our margin included. None: not an OpenRouter video model.

    Fills the length and resolution `data` leaves open, so the job that runs is the one that was priced.
    """
    name = data.get("model")
    deployments = router.get_model_list(model_name=name, team_id=team_id) or []
    if not deployments and (by_id := router.get_deployment(model_id=name)):
        deployments = [by_id.model_dump()]
    costs = []
    for deployment in deployments:
        params = deployment["litellm_params"]
        if params["model"].startswith(f"{PROVIDER}/"):
            model = params["model"].removeprefix(f"{PROVIDER}/")
            entry = (await openrouter_catalog(OpenRouterModelInfo.get_api_base(params.get("api_base")))).get(model)
            if entry is None:
                raise UnpricedVideo("the model is not in the OpenRouter catalog")
            data.update(default_fields(entry, data))
            margin = parse_margin((deployment.get("model_info") or {}).get("cost_margin"))
            costs.append(billed_cost(max_job_cost(entry, data), name, margin))
    return max(costs, default=None)


async def budgets_of(key, data: dict) -> list:
    from litellm.proxy import proxy_server as ps
    from litellm.proxy.auth.auth_checks import get_team_object, get_user_object
    from litellm.proxy.spend_tracking.budget_reservation import _get_budget_counters

    common = {"prisma_client": ps.prisma_client, "user_api_key_cache": ps.user_api_key_cache}
    team = await get_team_object(team_id=key.team_id, **common) if key.team_id else None
    user = await get_user_object(user_id=key.user_id, user_id_upsert=False, **common) if key.user_id else None
    return await _get_budget_counters(
        request_body=data, valid_token=key, team_object=team, user_object=user, end_user_id=key.end_user_id,
        proxy_logging_obj=ps.proxy_logging_obj,
        apply_user_budget_to_team_keys=ps.general_settings.get("apply_user_budget_to_team_keys") is True, **common,
    )  # fmt: skip


async def hold(key, counters: list, cost: float, partial: bool = False) -> dict | None:
    """Hold `cost` on every counter, or refuse. LiteLLM itself shrinks a hold to what is left, hence the check."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy.spend_tracking.budget_reservation import _native_budget_plan

    held = await _native_budget_plan(
        counters=counters, valid_token=key.model_copy(), reservation_cost=cost, input_token_counts={}, input_cost=0.0,
        fail_closed_budget_enforcement=False, proxy_logging_obj=ps.proxy_logging_obj,
    )  # fmt: skip
    if partial:
        return held
    by_counter = {e["counter_key"]: float(e["reserved_cost"]) for e in (held or {}).get("entries", [])}
    for counter in counters:
        left = by_counter.get(counter.counter_key, 0.0)
        if left < cost - 1e-9:
            await release(held)
            raise BudgetExceededError(
                current_cost=counter.max_budget - left, max_budget=counter.max_budget, entity_type=counter.entity_type,
                message=f"Budget has been exceeded! This video can cost up to ${cost:.2f}, but only ${left:.2f} of the "
                f"{counter.entity_type} budget is free. A shorter video or a lower resolution costs less.",
            )  # fmt: skip
    return held


async def release(held: dict | None) -> None:
    from litellm.proxy.spend_tracking.budget_reservation import release_budget_reservation

    if held:
        await release_budget_reservation(held)


async def release_if_not_created(call_id: str) -> None:
    """A cancelled create reaches neither the success nor the failure hook."""
    await asyncio.sleep(CREATE_TIMEOUT)
    await release(_creating.pop(call_id, None))


async def poll_job(video_id: str, key) -> tuple[str, float]:
    """Poll through the router as `key`: LiteLLM charges a completed job once, whoever polls it."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    metadata = {**LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(key), "user_api_key": key.token}
    model = decode_video_id_with_provider(video_id)["model_id"]
    video = await ps.llm_router.avideo_status(
        model=model, video_id=video_id, custom_llm_provider=PROVIDER, metadata=metadata
    )
    return video.status, float(video.hidden_params.get("response_cost") or 0)


async def settle(video_id: str, key, held: dict | None) -> None:
    """Wait for the job to end and be charged, then drop its hold."""
    started, unpriced = time.monotonic(), 0
    try:
        while (age := time.monotonic() - started) < JOB_TIMEOUT:
            await asyncio.sleep(POLL_INTERVAL if age < 3600 else SLOW_POLL_INTERVAL)
            try:
                status, cost = await poll_job(video_id, key)
            except Exception as e:  # noqa: BLE001  # the upstream may recover; the hold stays meanwhile
                verbose_proxy_logger.warning("openrouter_video: poll of %s failed: %s", video_id, e)
                continue
            if status == "failed":
                return
            if status == "completed":
                unpriced += cost <= 0
                if cost > 0:
                    await asyncio.sleep(CHARGE_DELAY)
                    return
                if unpriced >= PRICE_POLLS:
                    break
        verbose_proxy_logger.error("openrouter_video: %s was never priced, its hold is dropped uncharged", video_id)
    finally:
        await release(held)


async def resume_holds() -> None:
    """Rebuild the holds of the jobs a previous process left running."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy.auth.auth_checks import get_key_object

    while ps.prisma_client is None or ps.llm_router is None:
        await asyncio.sleep(1)
    rows = await ps.prisma_client.db.query_raw(
        """SELECT request_id, model_id, api_key, metadata->'spend_logs_metadata'->>$2 AS reserved
           FROM "LiteLLM_SpendLogs"
           WHERE custom_llm_provider = $1 AND call_type = 'avideo_generation' AND status = 'success'
             AND "startTime" > (now() AT TIME ZONE 'utc') - interval '24 hours'
             AND metadata->'spend_logs_metadata'->>$2 IS NOT NULL""",
        PROVIDER, HOLD_FIELD,
    )  # fmt: skip
    for row in rows:
        try:
            job = decode_video_id_with_provider(row["request_id"])
            video_id = encode_video_id_with_provider(
                job["video_id"], PROVIDER, job["model_id"], job.get("served_model"), row["model_id"] or None
            )
            cost_row = f"{canonical_video_id(video_id)}_video_cost"
            if await ps.prisma_client.db.query_raw(
                'SELECT 1 AS one FROM "LiteLLM_SpendLogs" WHERE request_id = $1 AND spend > 0', cost_row
            ):
                continue
            key = await get_key_object(
                hashed_token=row["api_key"], prisma_client=ps.prisma_client, user_api_key_cache=ps.user_api_key_cache
            )
            counters = await budgets_of(key, {})
            try:
                held = await hold(key, counters, float(row["reserved"]), partial=True) if counters else None
            except BudgetExceededError:
                held = None  # nothing left to hold, but the job still has to be charged
            _spawn(settle(video_id, key, held))
        except Exception:
            verbose_proxy_logger.exception("openrouter_video: could not resume %s", row["request_id"])


class OpenRouterVideo(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type != "avideo_generation":
            return data
        await self._hold(user_api_key_dict, data)
        if isinstance(data.get("input_references"), list):
            from litellm.proxy.utils import get_proxy_base_url

            try:
                data["input_references"] = await publish_clips(data["input_references"], get_proxy_base_url())
            except BaseException:
                await release(_creating.pop(data["litellm_call_id"], None))
                raise
        return data

    async def _hold(self, key, data) -> None:
        from litellm.proxy import proxy_server as ps

        if ps.llm_router is None or not (counters := await budgets_of(key, data)):
            return
        try:
            cost = await job_price_limit(data, ps.llm_router, key.team_id)
        except httpx.HTTPError as e:
            raise HTTPException(503, "Video prices are unavailable right now, retry later") from e
        except (UnpricedVideo, TypeError, ValueError, AttributeError) as e:
            raise HTTPException(400, f"The price of this video cannot be limited: {e}") from e
        if cost is None:
            return
        call_id = data["litellm_call_id"]
        _creating[call_id] = await hold(key, counters, cost)
        _spawn(release_if_not_created(call_id))
        metadata = data.setdefault("metadata", {})
        metadata["spend_logs_metadata"] = {**(metadata.get("spend_logs_metadata") or {}), HOLD_FIELD: cost}

    async def async_logging_hook(self, kwargs, result, call_type):
        """The router adds `litellm_metadata`, and the spend logs then skip the mark that _hold left in `metadata`."""
        params = kwargs.get("litellm_params") or {}
        marks = (params.get("metadata") or {}).get("spend_logs_metadata") or {}
        if HOLD_FIELD in marks and isinstance(params.get("litellm_metadata"), dict):
            params["litellm_metadata"]["spend_logs_metadata"] = marks
        return kwargs, result

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        held = _creating.pop(data.get("litellm_call_id"), None)
        if held:
            from litellm.proxy.video_endpoints.utils import encode_video_id_in_response

            # the id the caller gets: a job is charged once per spelling of its id
            video = encode_video_id_in_response(response, PROVIDER, data.get("model"))
            _spawn(settle(video.id, user_api_key_dict.model_copy(), held))

    async def async_post_call_failure_hook(
        self, request_data, original_exception, user_api_key_dict, traceback_str=None
    ):
        await release(_creating.pop(request_data.get("litellm_call_id"), None))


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
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return  # imported outside the proxy
        from litellm.proxy import proxy_server as ps

        # LiteLLM executes this file once per config entry that names it
        if not getattr(ps.app.state, "openrouter_video_resumed", False):
            ps.app.state.openrouter_video_resumed = True
            _spawn(resume_holds())


proxy_handler_instance = _Installed()