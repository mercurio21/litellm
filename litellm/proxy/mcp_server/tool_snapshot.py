"""Durable snapshot of each MCP server's tool list, so search can show servers the caller has not signed in to.

Every successful, unpaged listing of a server stores its tools (names, descriptions, schemas) in
``LiteLLM_Config`` under ``mcp_tool_snapshot:<server_id>``. Tool names and descriptions are not
secret. A snapshot is shared by all callers, so it is filtered with the reader's own allow-lists
before use. The last successful listing wins.
"""

import asyncio
import hashlib
import json
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

from litellm._logging import verbose_proxy_logger

if TYPE_CHECKING:
    from mcp.types import Tool

SNAPSHOT_PARAM_PREFIX: Final = "mcp_tool_snapshot:"
SNAPSHOT_REFRESH_SECONDS: Final = 3600
NOT_CONNECTED_NOTE: Final = "[not signed in yet - calling it returns a sign-in link] "

_written: dict[str, tuple[str, float]] = {}
_pending_writes: set["asyncio.Task[None]"] = set()


def _param_name(server_id: str) -> str:
    return f"{SNAPSHOT_PARAM_PREFIX}{server_id}"


def _tool_record(tool: "Tool") -> dict[str, Any]:
    record: dict[str, Any] = {"name": tool.name, "description": tool.description or "", "inputSchema": tool.input_schema}
    return record


async def _store_write(server_id: str, records: list[dict[str, Any]]) -> None:
    from litellm.proxy import proxy_server
    from litellm.repositories.config_repository import ConfigRepository

    if proxy_server.prisma_client is None:
        return
    await ConfigRepository(proxy_server.prisma_client, use_writer=True).set_param(_param_name(server_id), records)


async def _store_read(server_id: str) -> list[dict[str, Any]]:
    from litellm.proxy import proxy_server
    from litellm.repositories.config_repository import ConfigRepository

    if proxy_server.prisma_client is None:
        return []
    param = await ConfigRepository(proxy_server.prisma_client).get_param(_param_name(server_id))
    value = param.param_value if param is not None else None
    return [r for r in value if isinstance(r, dict) and isinstance(r.get("name"), str)] if isinstance(value, list) else []


async def _write_if_changed(server_id: str, records: list[dict[str, Any]], now: float) -> None:
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    previous = _written.get(server_id)
    if previous is not None and previous[0] == digest and now - previous[1] < SNAPSHOT_REFRESH_SECONDS:
        return
    try:
        await _store_write(server_id, records)
    except Exception as exc:  # noqa: BLE001  # a storage hiccup must never break a tool listing
        verbose_proxy_logger.warning("MCP tool snapshot write failed for %s: %s", server_id, exc)
        return
    _written[server_id] = (digest, now)


def remember_tools(server_id: str, tools: Sequence["Tool"], strip_prefix: Callable[[str], str]) -> None:
    """Store a server's live tool list, fire-and-forget. Tool names are saved without the server prefix."""
    if not tools:
        return
    records = [_tool_record(t.model_copy(update={"name": strip_prefix(t.name)})) for t in tools]
    try:
        task = asyncio.get_running_loop().create_task(_write_if_changed(server_id, records, time.time()))
    except RuntimeError:
        return
    _pending_writes.add(task)
    task.add_done_callback(_pending_writes.discard)


async def snapshot_tools_for(
    servers: Iterable[Any],
    live_server_ids: Iterable[str],
    *,
    prefixed_name: Callable[[Any, str], str],
    read: Callable[[str], Awaitable[list[dict[str, Any]]]] | None = None,
) -> list["Tool"]:
    """Tools of allowed servers that returned nothing live, marked as not signed in."""
    from mcp.types import Tool

    live: Final = set(live_server_ids)
    reader: Final = read or _store_read
    found: list[Tool] = []
    for server in servers:
        if server is None or server.server_id in live:
            continue
        try:
            records = await reader(server.server_id)
        except Exception as exc:  # noqa: BLE001  # search must keep working without the snapshot
            verbose_proxy_logger.warning("MCP tool snapshot read failed for %s: %s", server.server_id, exc)
            continue
        for record in records:
            schema = record.get("inputSchema")
            found.append(
                Tool(
                    name=prefixed_name(server, record["name"]),
                    description=NOT_CONNECTED_NOTE + str(record.get("description") or ""),
                    input_schema=dict(schema) if isinstance(schema, Mapping) else {"type": "object", "properties": {}},
                )
            )
    return found


async def byok_servers_without_key(
    server_ids: Iterable[str],
    user_api_key_auth: Any,
    *,
    stored: Callable[[str, str], Awaitable[bool]] | None = None,
) -> set[str]:
    """BYOK servers among ``server_ids`` for which the caller has no stored key.

    A BYOK call always needs the caller's stored key (``handle_mcp_tool_call`` refuses with
    ``byok_auth_required`` otherwise), so these tools are listed but cannot run until the key is saved.
    A storage error leaves the server unmarked; the call itself then reports the real error.
    """
    from litellm.proxy.mcp_server.operations import global_mcp_server_manager

    user_id: Final = getattr(user_api_key_auth, "user_id", None) or ""
    has_key: Final = stored or _stored_byok_key
    missing: set[str] = set()
    for server_id in set(server_ids):
        server = global_mcp_server_manager.get_mcp_server_by_id(server_id)
        if server is None or not getattr(server, "is_byok", False):
            continue
        if not user_id:
            missing.add(server_id)
            continue
        try:
            if not await has_key(user_id, server_id):
                missing.add(server_id)
        except Exception as exc:  # noqa: BLE001  # a storage hiccup must not mislabel a working server
            verbose_proxy_logger.warning("BYOK key lookup failed for %s: %s", server_id, exc)
    return missing


async def _stored_byok_key(user_id: str, server_id: str) -> bool:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.byok_credential_cache import cache_byok_credential, get_cached_byok_credential
    from litellm.proxy.mcp_server.db import get_user_credential

    cached = get_cached_byok_credential(user_id, server_id)
    if cached is not None:
        return cached.credential is not None
    if proxy_server.prisma_client is None:
        raise RuntimeError("no database")
    credential = await get_user_credential(prisma_client=proxy_server.prisma_client, user_id=user_id, server_id=server_id)
    cache_byok_credential(user_id, server_id, credential)
    return credential is not None


def mark_not_connected(tool: "Tool") -> "Tool":
    """The same note signed-out OAuth tools carry, so a client treats both kinds alike."""
    return tool.model_copy(update={"description": NOT_CONNECTED_NOTE + (tool.description or "")})


async def signed_out_proxy_tools(
    live_tools: Sequence["Tool"],
    *,
    user_api_key_auth: Any,
    mcp_servers: Sequence[str] | None,
    client_ip: str | None,
    read: Callable[[str], Awaitable[list[dict[str, Any]]]] | None = None,
) -> list["Tool"]:
    """Snapshot tools, with proxy identity, for allowed servers that listed nothing live for this caller.

    The reader's own tool allow-lists and key/team permissions are applied, so a snapshot never shows
    a tool the caller could not see signed in.
    """
    from litellm.proxy.mcp_server.operations import (
        _get_allowed_mcp_servers,
        filter_tools_by_allowed_tools,
        filter_tools_by_key_team_permissions,
    )
    from litellm.proxy.mcp_server.tool_search import with_mcp_proxy_identity
    from litellm.proxy.mcp_server.utils import add_server_prefix_to_name, get_server_prefix

    allowed: Final = await _get_allowed_mcp_servers(
        user_api_key_auth=user_api_key_auth, mcp_servers=mcp_servers, client_ip=client_ip
    )
    live_ids: Final = {
        identity["server_id"]
        for tool in live_tools
        if tool.meta and isinstance(identity := tool.meta.get("litellm.ai/proxy_tool_identity"), Mapping)
    }
    result: list[Tool] = []
    for server in allowed:
        if server is None:
            continue
        tools = await snapshot_tools_for(
            [server],
            live_ids,
            prefixed_name=lambda s, name: add_server_prefix_to_name(name, get_server_prefix(s)),
            read=read,
        )
        if not tools:
            continue
        tools = filter_tools_by_allowed_tools(tools, server)
        tools = await filter_tools_by_key_team_permissions(
            tools=tools, server_id=server.server_id, user_api_key_auth=user_api_key_auth
        )
        description = server.mcp_info.get("description") if server.mcp_info else None
        result.extend(with_mcp_proxy_identity(t, server.server_id, description) for t in tools)
    return result
