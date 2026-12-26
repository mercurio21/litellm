"""The video catalog lists only the caller's OpenRouter models, under the proxy's names."""

import httpx
import pytest

from litellm.proxy.video_endpoints import catalog
from litellm.router import Router


def _router() -> Router:
    return Router(
        model_list=[
            {"model_name": "video/wan", "litellm_params": {"model": "openrouter/alibaba/happywan", "api_key": "k"}},
            {"model_name": "video/other", "litellm_params": {"model": "openrouter/x/other", "api_key": "k"}},
            {"model_name": "chat", "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"}},
        ]
    )


class _Client:
    fail = False

    async def get(self, url: str) -> httpx.Response:
        if self.fail:
            raise httpx.ConnectError("down")
        entries = [{"id": "alibaba/happywan", "supported_tasks": ["edit"]}, {"id": "x/other"}]
        return httpx.Response(200, json={"data": entries}, request=httpx.Request("GET", url))


@pytest.fixture
def client(monkeypatch):
    client = _Client()
    monkeypatch.setattr(catalog, "_cache", {})
    monkeypatch.setattr(catalog, "get_async_httpx_client", lambda **_: client)
    return client


async def test_only_the_given_models_under_the_proxy_names(client):
    found = await catalog.video_catalog(["video/wan", "chat"], _router(), None)
    assert found == ({"id": "video/wan", "supported_tasks": ["edit"]},)


async def test_last_known_catalog_survives_an_outage(client, monkeypatch):
    first = await catalog.video_catalog(["video/wan"], _router(), None)
    client.fail = True
    monkeypatch.setattr(catalog, "_TTL_SECONDS", 0.0)
    assert await catalog.video_catalog(["video/wan"], _router(), None) == first


async def test_outage_without_a_known_catalog_raises(client):
    client.fail = True
    with pytest.raises(httpx.ConnectError):
        await catalog.video_catalog(["video/wan"], _router(), None)
