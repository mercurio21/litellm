import ast
import asyncio
from pathlib import Path
from typing import Any

import sys
import types

_SOURCE = Path(__file__).resolve().parents[4] / "litellm" / "proxy" / "mcp_server" / "tool_search.py"


def _load():
    tree = ast.parse(_SOURCE.read_text())
    body = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "_needs_sign_in"]
    scope: dict[str, Any] = {"Any": Any}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(_SOURCE), "exec"), scope)
    return scope["_needs_sign_in"]


needs_sign_in = _load()
connect_ticket = types.ModuleType("litellm.proxy.mcp_server.connect_ticket")


def _stub(monkeypatch, fn):
    connect_ticket.connection_status = fn
    # the function imports lazily, so a stub module in sys.modules stands in for the heavy real one
    monkeypatch.setitem(sys.modules, "litellm.proxy.mcp_server.connect_ticket", connect_ticket)


def _status(connected, pending):
    async def fake(_auth, _ip):
        return connected, pending

    return fake


def test_signed_out_server_gets_a_sign_in_link(monkeypatch):
    _stub(monkeypatch, _status([], ["github"]))
    assert asyncio.run(needs_sign_in("github", None, None)) is True


def test_connected_server_that_listed_nothing_is_an_upstream_fault_not_a_sign_in(monkeypatch):
    _stub(monkeypatch, _status(["github"], []))
    assert asyncio.run(needs_sign_in("github", None, None)) is False


def test_server_without_personal_login_needs_no_sign_in(monkeypatch):
    _stub(monkeypatch, _status([], []))
    assert asyncio.run(needs_sign_in("github", None, None)) is False
