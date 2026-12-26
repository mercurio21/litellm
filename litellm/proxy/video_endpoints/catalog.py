"""
`GET /v1/videos/models`: OpenRouter's video model catalog, narrowed to what the calling key may use.

Entries keep OpenRouter's shape (durations, resolutions, input modalities, tasks), so a client written for
OpenRouter can build its requests from them; `id` is the proxy's model name.
"""

import time
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.llms.openrouter.common_utils import OpenRouterModelInfo
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from litellm.router import Router

_TTL_SECONDS: Final = 300.0
_PREFIX: Final = "openrouter/"


class _Catalog(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[dict[str, object], ...]


_cache: Final[dict[str, tuple[float, Mapping[str, Mapping[str, object]]]]] = {}


async def _openrouter_catalog(api_base: str) -> Mapping[str, Mapping[str, object]]:
    """OpenRouter's entries by model id; the last known ones when it does not answer."""
    cached: Final = _cache.get(api_base)
    if cached is not None and time.monotonic() - cached[0] < _TTL_SECONDS:
        return cached[1]
    try:
        client: Final = get_async_httpx_client(llm_provider=LlmProviders.OPENROUTER, params={"timeout": 10.0})
        response: Final = await client.get(join_api_base(api_base, "videos/models"))
        response.raise_for_status()
        entries: Final = {str(e["id"]): e for e in _Catalog.model_validate_json(response.content).data if e.get("id")}
    except Exception as e:  # noqa: BLE001  # any failure of a read-only catalog falls back to the last known one
        if cached is None:
            raise
        verbose_proxy_logger.warning("OpenRouter video catalog unavailable, serving the last known one: %s", e)
        return cached[1]
    _cache[api_base] = (time.monotonic(), entries)
    return entries


async def video_catalog(
    model_names: Iterable[str], llm_router: "Router", team_id: str | None
) -> tuple[Mapping[str, object], ...]:
    found: Final[list[Mapping[str, object]]] = []
    for name in dict.fromkeys(model_names):
        for deployment in llm_router.registry().deployments(name, team_id=team_id) or ():
            params = deployment["litellm_params"]
            model = str(params.get("model") or "")
            if not model.startswith(_PREFIX):
                continue
            api_base = OpenRouterModelInfo.get_api_base(params.get("api_base"))
            entry = (await _openrouter_catalog(str(api_base))).get(model.removeprefix(_PREFIX))
            if entry is not None:
                found.append({**entry, "id": name})
                break
    return tuple(found)
