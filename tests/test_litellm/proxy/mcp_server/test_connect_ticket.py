import base64
import importlib.util
import pathlib

import pytest

_PATH = pathlib.Path(__file__).parents[4] / "litellm/proxy/mcp_server/connect_ticket.py"
_spec = importlib.util.spec_from_file_location("connect_ticket_under_test", _PATH)
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


@pytest.fixture(autouse=True)
def reversible_cipher(monkeypatch):
    monkeypatch.setattr(ct, "_encrypt", lambda v: base64.urlsafe_b64encode(v.encode()).decode())

    def _dec(v):
        try:
            return base64.urlsafe_b64decode(v.encode()).decode()
        except Exception:
            return None

    monkeypatch.setattr(ct, "_decrypt", _dec)


def test_valid_ticket_returns_owner():
    t = ct.seal_connect_ticket("u1", "srv", now=lambda: 1000)
    assert ct.open_connect_ticket(t, "srv", now=lambda: 1100) == "u1"


def test_expired_ticket_rejected():
    t = ct.seal_connect_ticket("u1", "srv", now=lambda: 1000)
    assert ct.open_connect_ticket(t, "srv", now=lambda: 1000 + ct.CONNECT_TICKET_TTL_SECONDS + 1) is None


def test_other_server_rejected():
    t = ct.seal_connect_ticket("u1", "srv", now=lambda: 1000)
    assert ct.open_connect_ticket(t, "other", now=lambda: 1001) is None


def test_garbage_and_wrong_prefix_rejected():
    assert ct.open_connect_ticket("nope", "srv") is None
    assert ct.open_connect_ticket(ct.CONNECT_TICKET_PREFIX + "###", "srv") is None


def test_summary_lists_pending_first_and_connected_after():
    text = ct.render_connect_summary(["trello"], ["google_calendar", "google_chat"])
    assert text.startswith("Not connected yet")
    assert "google_calendar, google_chat" in text
    assert text.endswith("Already connected: trello.")


def test_summary_when_nothing_needs_login():
    assert ct.render_connect_summary([], []) == "No server needs a personal login for this key."


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(needs_user_oauth_token=True, oauth_state="valid", is_byok=False, has_user_credential=None), True),
        (dict(needs_user_oauth_token=True, oauth_state="refreshable", is_byok=False, has_user_credential=None), True),
        (dict(needs_user_oauth_token=True, oauth_state="absent", is_byok=False, has_user_credential=None), False),
        (dict(needs_user_oauth_token=True, oauth_state=None, is_byok=False, has_user_credential=None), False),
        (dict(needs_user_oauth_token=False, oauth_state=None, is_byok=True, has_user_credential=True), True),
        (dict(needs_user_oauth_token=False, oauth_state=None, is_byok=True, has_user_credential=False), False),
        (dict(needs_user_oauth_token=False, oauth_state=None, is_byok=False, has_user_credential=None), True),
    ],
)
def test_caller_connected_per_auth_type(kwargs, expected):
    assert ct.caller_connected(**kwargs) is expected


def test_byok_server_is_connectable_and_gets_a_form_link(monkeypatch):
    import asyncio
    import sys
    import types

    class S:
        server_id, alias, needs_user_oauth_token, is_byok = "srv-1", "tg", False, True

    ops = types.ModuleType("litellm.proxy.mcp_server.operations")

    async def _allowed(**_):
        return [S()]

    ops._get_allowed_mcp_servers = _allowed
    utils = types.ModuleType("litellm.proxy.mcp_server.oauth_utils")
    utils.configured_proxy_base_url = lambda: "https://gw"
    monkeypatch.setitem(sys.modules, "litellm.proxy.mcp_server.operations", ops)
    monkeypatch.setitem(sys.modules, "litellm.proxy.mcp_server.oauth_utils", utils)

    auth = types.SimpleNamespace(user_id="u1")
    result = asyncio.run(ct.handle_connect_tool({"server": "tg"}, auth, None))
    text = result.content[0].text
    assert "https://gw/v1/mcp/oauth/authorize?ticket=" in text and "server_id=srv-1" in text
    assert "redirect_uri" not in text


def test_ticket_lives_24_hours():
    t = ct.seal_connect_ticket("u1", "srv", now=lambda: 1000)
    assert ct.open_connect_ticket(t, "srv", now=lambda: 1000 + 24 * 3600 - 1) == "u1"
    assert ct.open_connect_ticket(t, "srv", now=lambda: 1000 + 24 * 3600 + 1) is None


def test_ttl_label():
    assert ct._ttl_label(24 * 3600) == "24 h"
    assert ct._ttl_label(90 * 60) == "90 min"

def _oauth_server(info):
    import types

    return types.SimpleNamespace(server_id="srv-a", alias="avito", needs_user_oauth_token=True, is_byok=False, mcp_info=info)


@pytest.mark.parametrize(
    "info, expected",
    [
        (None, None),
        ({}, None),
        ({"public_connect_base": "https://agenthermes.ru/connect/"}, "https://agenthermes.ru/connect"),
        ({"public_connect_base": "http://agenthermes.ru/connect"}, None),
        ({"public_connect_base": "https://u:p@agenthermes.ru"}, None),
        ({"public_connect_base": "https://agenthermes.ru/connect?x=1"}, None),
        ({"public_connect_base": 42}, None),
    ],
)
def test_public_connect_base_accepts_only_plain_https(info, expected):
    assert ct.public_connect_base(_oauth_server(info)) == expected


def test_upstream_callback_follows_public_base():
    assert ct.upstream_callback_url(_oauth_server(None), "https://gw") == "https://gw/callback"
    site = _oauth_server({"public_connect_base": "https://agenthermes.ru/connect"})
    assert ct.upstream_callback_url(site, "https://gw") == "https://agenthermes.ru/connect/callback"


def test_oauth_connect_link_starts_on_public_site(monkeypatch):
    import asyncio
    import sys
    import types
    from urllib.parse import parse_qs, urlparse

    server = _oauth_server({"public_connect_base": "https://agenthermes.ru/connect"})
    ops = types.ModuleType("litellm.proxy.mcp_server.operations")

    async def _allowed(**_):
        return [server]

    ops._get_allowed_mcp_servers = _allowed
    utils = types.ModuleType("litellm.proxy.mcp_server.oauth_utils")
    utils.configured_proxy_base_url = lambda: "https://gw"
    monkeypatch.setitem(sys.modules, "litellm.proxy.mcp_server.operations", ops)
    monkeypatch.setitem(sys.modules, "litellm.proxy.mcp_server.oauth_utils", utils)

    text = asyncio.run(ct.handle_connect_tool({"server": "avito"}, types.SimpleNamespace(user_id="u1"), None)).content[0].text
    link = urlparse(text.rsplit(" ", 1)[-1])
    assert (link.scheme, link.netloc, link.path) == ("https", "agenthermes.ru", "/connect/avito/authorize")
    # No gateway URL in a link that opens on the public site; /authorize derives the redirect itself.
    assert "redirect_uri" not in parse_qs(link.query)
    assert "gw" not in text


@pytest.mark.parametrize("base", ["https://agenthermes.ru/connect", None])
def test_byok_connect_link_uses_public_key_page_when_configured(monkeypatch, base):
    import asyncio
    import sys
    import types
    from urllib.parse import parse_qs, urlparse

    info = {"byok_fields": ["X-Npd-Inn"], **({"public_connect_base": base} if base else {})}
    server = types.SimpleNamespace(server_id="srv-n", alias="moy_nalog", needs_user_oauth_token=False, is_byok=True, mcp_info=info)
    ops = types.ModuleType("litellm.proxy.mcp_server.operations")

    async def _allowed(**_):
        return [server]

    ops._get_allowed_mcp_servers = _allowed
    utils = types.ModuleType("litellm.proxy.mcp_server.oauth_utils")
    utils.configured_proxy_base_url = lambda: "https://gw"
    monkeypatch.setitem(sys.modules, "litellm.proxy.mcp_server.operations", ops)
    monkeypatch.setitem(sys.modules, "litellm.proxy.mcp_server.oauth_utils", utils)

    text = asyncio.run(ct.handle_connect_tool({"server": "moy_nalog"}, types.SimpleNamespace(user_id="u1"), None)).content[0].text
    link = urlparse(text.rsplit(" ", 1)[-1])
    if base:
        assert (link.netloc, link.path, link.query) == ("agenthermes.ru", "/connect/moy_nalog/", "")
    else:
        assert (link.netloc, link.path, link.fragment) == ("gw", "/v1/mcp/oauth/authorize", "")
    sent = parse_qs(link.fragment or link.query)
    assert sent["server_id"] == ["srv-n"]
    assert ct.open_connect_ticket(sent["ticket"][0], "srv-n") == "u1"
