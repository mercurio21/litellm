import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest
from mcp.types import Tool

_PATH = Path(__file__).resolve().parents[4] / "litellm" / "proxy" / "mcp_server" / "tool_snapshot.py"
for name in ("litellm", "litellm._logging"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["litellm._logging"].verbose_proxy_logger = types.SimpleNamespace(warning=lambda *a, **k: None)
_spec = importlib.util.spec_from_file_location("tool_snapshot", _PATH)
ts = importlib.util.module_from_spec(_spec)
sys.modules["tool_snapshot"] = ts
_spec.loader.exec_module(ts)


def _server(server_id: str):
    return types.SimpleNamespace(server_id=server_id, alias=server_id)


def _prefixed(server, name: str) -> str:
    return f"{server.alias}-{name}"


def test_signed_out_server_gets_its_stored_tools_marked():
    store = {"gh": [{"name": "list_prs", "description": "List pull requests", "inputSchema": {"type": "object"}}]}

    async def read(server_id):
        return store.get(server_id, [])

    tools = asyncio.run(ts.snapshot_tools_for([_server("gh")], [], prefixed_name=_prefixed, read=read))
    assert [t.name for t in tools] == ["gh-list_prs"]
    assert tools[0].description.startswith(ts.NOT_CONNECTED_NOTE)
    assert "List pull requests" in tools[0].description


def test_server_that_listed_live_is_not_duplicated():
    async def read(server_id):
        return [{"name": "x", "description": "", "inputSchema": {"type": "object"}}]

    tools = asyncio.run(ts.snapshot_tools_for([_server("gh"), _server("tr")], ["gh"], prefixed_name=_prefixed, read=read))
    assert [t.name for t in tools] == ["tr-x"]


def test_storage_failure_hides_only_that_server():
    async def read(server_id):
        if server_id == "gh":
            raise RuntimeError("db down")
        return [{"name": "x", "description": "", "inputSchema": {"type": "object"}}]

    tools = asyncio.run(ts.snapshot_tools_for([_server("gh"), _server("tr")], [], prefixed_name=_prefixed, read=read))
    assert [t.name for t in tools] == ["tr-x"]


def test_remember_strips_prefix_and_writes_once_until_it_changes(monkeypatch):
    writes = []

    async def write(server_id, records):
        writes.append((server_id, records))

    monkeypatch.setattr(ts, "_store_write", write)
    ts._written.clear()
    tools = [Tool(name="gh-list_prs", description="d", input_schema={"type": "object"})]

    async def run():
        ts.remember_tools("gh", tools, lambda n: n.removeprefix("gh-"))
        ts.remember_tools("gh", tools, lambda n: n.removeprefix("gh-"))
        await asyncio.gather(*list(ts._pending_writes))
        await asyncio.sleep(0)
        ts.remember_tools("gh", tools, lambda n: n.removeprefix("gh-"))
        await asyncio.gather(*list(ts._pending_writes))
        ts.remember_tools("gh", [], lambda n: n)

    asyncio.run(run())
    assert len(writes) == 1
    assert writes[0][1][0]["name"] == "list_prs"


def _with_servers(monkeypatch, servers):
    ops = types.ModuleType("litellm.proxy.mcp_server.operations")
    ops.global_mcp_server_manager = types.SimpleNamespace(get_mcp_server_by_id=servers.get)
    monkeypatch.setitem(sys.modules, "litellm.proxy.mcp_server.operations", ops)


def test_byok_server_without_a_stored_key_is_reported(monkeypatch):
    _with_servers(monkeypatch, {
        "ys": types.SimpleNamespace(is_byok=True),
        "yt": types.SimpleNamespace(is_byok=True),
        "gh": types.SimpleNamespace(is_byok=False),
    })
    saved = {("u1", "yt")}

    async def stored(user_id, server_id):
        return (user_id, server_id) in saved

    caller = types.SimpleNamespace(user_id="u1")
    missing = asyncio.run(ts.byok_servers_without_key(["ys", "yt", "gh", "ys", "gone"], caller, stored=stored))
    assert missing == {"ys"}


def test_byok_key_lookup_error_leaves_the_server_unmarked(monkeypatch):
    _with_servers(monkeypatch, {"ys": types.SimpleNamespace(is_byok=True)})

    async def stored(user_id, server_id):
        raise RuntimeError("db down")

    caller = types.SimpleNamespace(user_id="u1")
    assert asyncio.run(ts.byok_servers_without_key(["ys"], caller, stored=stored)) == set()


def test_byok_caller_without_identity_cannot_use_the_server(monkeypatch):
    _with_servers(monkeypatch, {"ys": types.SimpleNamespace(is_byok=True)})

    async def stored(user_id, server_id):
        raise AssertionError("not consulted without a user")

    caller = types.SimpleNamespace(user_id=None)
    assert asyncio.run(ts.byok_servers_without_key(["ys"], caller, stored=stored)) == {"ys"}


def test_mark_not_connected_uses_the_oauth_note():
    tool = Tool(name="yandex_search-search", description="Search the web", input_schema={"type": "object"})
    marked = ts.mark_not_connected(tool)
    assert marked.description == ts.NOT_CONNECTED_NOTE + "Search the web"
    assert marked.name == tool.name and tool.description == "Search the web"
