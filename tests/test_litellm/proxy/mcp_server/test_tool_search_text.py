import ast
import textwrap
from pathlib import Path

from mcp.types import Tool

_SOURCE = Path(__file__).resolve().parents[4] / "litellm" / "proxy" / "mcp_server" / "tool_search.py"
_KEY = "litellm.ai/proxy_server_description"


def _load():
    tree = ast.parse(_SOURCE.read_text())
    wanted = {"with_mcp_proxy_identity", "_tool_text"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    scope = {
        "Tool": Tool,
        "Final": __import__("typing").Final,
        "MCPProxyToolIdentity": dict,
        "_MCP_PROXY_IDENTITY_META_KEY": "litellm.ai/proxy_tool_identity",
        "_MCP_PROXY_SERVER_DESCRIPTION_META_KEY": _KEY,
        "_MAX_SEARCHED_DESCRIPTION_CHARS": 2000,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(_SOURCE), "exec"), scope)
    return scope["with_mcp_proxy_identity"], scope["_tool_text"]


with_identity, tool_text = _load()


def _tool() -> Tool:
    return Tool(name="google_gmail-list_drafts", description="List drafts", input_schema={"type": "object"})


def test_server_description_is_searched_but_not_shown():
    tool = with_identity(_tool(), "srv", "Gmail: email inbox, drafts, send and reply")
    assert tool_text(tool).splitlines() == [
        "google_gmail-list_drafts",
        "List drafts",
        "Gmail: email inbox, drafts, send and reply",
    ]
    assert tool.description == "List drafts"


def test_without_server_description_text_is_unchanged():
    assert tool_text(with_identity(_tool(), "srv")) == "google_gmail-list_drafts\nList drafts"
    assert tool_text(_tool()) == "google_gmail-list_drafts\nList drafts"


def test_long_description_is_cut_for_the_index_only():
    tool = Tool(name="docs-update_doc", description="x" * 36000, input_schema={"type": "object"})
    assert len(tool_text(tool)) == len("docs-update_doc") + 1 + 2000
    assert len(tool.description) == 36000
