"""Passwordless per-user OAuth connect for agents.

An agent that holds a virtual key calls the ``mcp_connect`` tool; the gateway answers with a
link (valid 24 hours) to ``/{alias}/authorize`` carrying a sealed ticket naming the key's owner and the
server. The person opens the link, signs in at the upstream (Atlassian, Google, ...) and the
gateway itself exchanges the code and stores the token under the ticket's owner. No gateway
login is involved, and the ticket cannot be reused for another server or after it expires.
"""

import json
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Final
from urllib.parse import urlencode

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

CONNECT_TOOL_NAME: Final = "mcp_connect"
CONNECT_TICKET_PREFIX: Final = "llm_cticket_"
CONNECT_TICKET_TTL_SECONDS: Final = 24 * 3600


def _ttl_label(seconds: int) -> str:
    """'24 h' for whole hours, otherwise minutes: the link text tells the person how long it works."""
    return f"{seconds // 3600} h" if seconds % 3600 == 0 else f"{seconds // 60} min"

CONNECT_TOOL_DEFINITION: Final = {
    "name": CONNECT_TOOL_NAME,
    "description": (
        "Connect your account on an MCP server that needs a personal login (Trello, Google, ...). "
        "Returns a link to open in a browser; after signing in the token is stored for you. "
        "Call without arguments to list the servers you can connect."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"server": {"type": "string", "description": "Server alias, e.g. trello."}},
    },
}


def render_connect_summary(connected: list[str], pending: list[str]) -> str:
    """One line telling the agent which personal-login servers still need a sign-in."""
    parts: Final = []
    if pending:
        parts.append("Not connected yet (call this tool with server=<name> to sign in): " + ", ".join(sorted(pending)) + ".")
    if connected:
        parts.append("Already connected: " + ", ".join(sorted(connected)) + ".")
    return " ".join(parts) or "No server needs a personal login for this key."


def caller_connected(*, needs_user_oauth_token: bool, oauth_state: str | None, is_byok: bool, has_user_credential: bool | None) -> bool:
    """Whether the calling key can use a server without a sign-in step; the router's own answer for every auth type.

    Personal OAuth: a stored grant (valid, or refreshable). BYOK: a stored user credential. Anything else needs no
    personal login, so it is usable as is."""
    if needs_user_oauth_token:
        return oauth_state is not None and oauth_state != "absent"
    if is_byok:
        return bool(has_user_credential)
    return True


async def connection_status(
    user_api_key_auth: "UserAPIKeyAuth | None", client_ip: str | None
) -> tuple[list[str], list[str]]:
    """Split the key's personal-login servers into (connected, pending) for the key owner."""
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.db import get_user_oauth_credential, has_user_credential, oauth_grant_state
    from litellm.proxy.mcp_server.operations import _get_allowed_mcp_servers

    user_id: Final = getattr(user_api_key_auth, "user_id", None)
    allowed: Final = await _get_allowed_mcp_servers(user_api_key_auth=user_api_key_auth, mcp_servers=None, client_ip=client_ip)
    connected: Final[list[str]] = []
    pending: Final[list[str]] = []
    for server in allowed:
        if not _connectable(server):
            continue
        state = "absent"
        if user_id and proxy_server.prisma_client is not None:
            try:
                if getattr(server, "needs_user_oauth_token", False):
                    state = oauth_grant_state(await get_user_oauth_credential(proxy_server.prisma_client, user_id, server.server_id))
                elif await has_user_credential(proxy_server.prisma_client, user_id, server.server_id):
                    state = "valid"
            except Exception:  # noqa: BLE001  # a storage hiccup must not hide the tool; show the server as pending
                state = "absent"
        (pending if state == "absent" else connected).append(str(_server_label(server)))
    return connected, pending


async def connect_tool_definition(user_api_key_auth: "UserAPIKeyAuth | None", client_ip: str | None) -> dict:
    """The tool definition with the live connection status appended to its description."""
    connected, pending = await connection_status(user_api_key_auth, client_ip)
    return {**CONNECT_TOOL_DEFINITION, "description": f"{CONNECT_TOOL_DEFINITION['description']} {render_connect_summary(connected, pending)}"}


def _encrypt(value: str) -> str:
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper

    return encrypt_value_helper(value)


def _decrypt(value: str) -> str | None:
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper

    return decrypt_value_helper(value, "connect_ticket", return_original_value=False)


def seal_connect_ticket(
    user_id: str,
    server_id: str,
    *,
    now: Callable[[], float] = time.time,
    ttl_seconds: int = CONNECT_TICKET_TTL_SECONDS,
) -> str:
    payload: Final = json.dumps({"u": user_id, "s": server_id, "e": int(now()) + ttl_seconds}, sort_keys=True)
    return CONNECT_TICKET_PREFIX + _encrypt(payload)


def open_connect_ticket(ticket: str, server_id: str, *, now: Callable[[], float] = time.time) -> str | None:
    """Return the ticket's owner when it is genuine, unexpired and issued for ``server_id``."""
    if not ticket.startswith(CONNECT_TICKET_PREFIX):
        return None
    decrypted: Final = _decrypt(ticket[len(CONNECT_TICKET_PREFIX) :])
    if not isinstance(decrypted, str):
        return None
    try:
        data: Final = json.loads(decrypted)
        owner, bound_server, expires = data["u"], data["s"], data["e"]
    except (ValueError, KeyError, TypeError):
        return None
    if not (isinstance(owner, str) and owner and isinstance(bound_server, str) and isinstance(expires, int)):
        return None
    if bound_server != server_id or expires < now():
        return None
    return owner


def _connectable(server: object) -> bool:
    """A server that needs a personal sign-in: per-user OAuth, or a BYOK key typed into the gateway's form."""
    return server is not None and (getattr(server, "needs_user_oauth_token", False) or getattr(server, "is_byok", False))


PUBLIC_CONNECT_BASE_KEY: Final = "public_connect_base"


def public_connect_base(server: object) -> str | None:
    """The public site that fronts this server's sign-in (``mcp_info.public_connect_base``), or None.

    Some users cannot reach the gateway's own origin, so a server may opt into a first-party site that
    proxies ``/{alias}/authorize`` and ``/callback`` to the gateway. The connect link then starts on that
    site and the upstream returns the browser to ``{base}/callback`` there. Only plain https origins
    (optionally with a path) are honored; anything else falls back to the gateway origin.
    """
    from urllib.parse import urlparse

    info: Final = getattr(server, "mcp_info", None)
    raw: Final = info.get(PUBLIC_CONNECT_BASE_KEY) if isinstance(info, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    value: Final = raw.strip().rstrip("/")
    parsed: Final = urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        return None
    return value


LOOPBACK_CALLBACK_KEY: Final = "loopback_callback_url"


def loopback_callback_url(server: object) -> str | None:
    """``mcp_info.loopback_callback_url``: the redirect_uri for upstreams that register loopback clients only.

    Nothing listens there. The browser stops on that address and the person pastes it into the public
    connect site, which hands ``code`` and ``state`` to ``/callback``. Only ``http://127.0.0.1:<port>/<path>``
    is honored, so the code can never be sent to another host.
    """
    from urllib.parse import urlparse

    info: Final = getattr(server, "mcp_info", None)
    raw: Final = info.get(LOOPBACK_CALLBACK_KEY) if isinstance(info, dict) else None
    if not isinstance(raw, str):
        return None
    try:
        parsed: Final = urlparse(raw)
        port: Final = parsed.port
    except ValueError:
        return None
    if not port or raw != f"http://127.0.0.1:{port}{parsed.path}" or not parsed.path.startswith("/"):
        return None
    return raw


def upstream_callback_url(server: object, gateway_base_url: str) -> str:
    """The redirect_uri sent upstream: a loopback override, else the public site's callback, else the gateway's."""
    loopback: Final = loopback_callback_url(server)
    if loopback:
        return loopback
    base: Final = public_connect_base(server)
    return f"{base}/callback" if base else f"{gateway_base_url}/callback"


def _server_label(server: object) -> str:
    return getattr(server, "alias", None) or getattr(server, "server_name", None) or getattr(server, "server_id", "")


async def handle_connect_tool(
    arguments: dict[str, object] | None,
    user_api_key_auth: "UserAPIKeyAuth | None",
    client_ip: str | None,
):
    from mcp.types import CallToolResult, TextContent

    from litellm.proxy.mcp_server.oauth_utils import configured_proxy_base_url

    def _reply(text: str, is_error: bool = False) -> CallToolResult:
        return CallToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)

    user_id: Final = getattr(user_api_key_auth, "user_id", None)
    base_url: Final = configured_proxy_base_url()
    if not user_id:
        return _reply("This key has no owner, so a personal login cannot be attached to it.", True)
    if base_url is None:
        return _reply("PROXY_BASE_URL is not configured on the gateway.", True)

    from litellm.proxy.mcp_server.operations import _get_allowed_mcp_servers

    allowed: Final = await _get_allowed_mcp_servers(user_api_key_auth=user_api_key_auth, mcp_servers=None, client_ip=client_ip)
    connectable: Final = [s for s in allowed if _connectable(s)]
    requested: Final = (arguments or {}).get("server")
    if not isinstance(requested, str) or not requested.strip():
        connected, pending = await connection_status(user_api_key_auth, client_ip)
        return _reply(render_connect_summary(connected, pending))
    wanted: Final = requested.strip().lower()
    match: Final = next(
        (
            s
            for s in connectable
            if wanted in {str(_server_label(s)).lower(), str(getattr(s, "server_id", "")).lower()}
        ),
        None,
    )
    if match is None:
        return _reply(f"No connectable server named '{requested}' for this key.", True)
    ticket: Final = seal_connect_ticket(user_id, match.server_id)
    valid: Final = _ttl_label(CONNECT_TICKET_TTL_SECONDS)
    if not getattr(match, "needs_user_oauth_token", False):
        form: Final = urlencode({"ticket": ticket, "server_id": match.server_id})
        site: Final = public_connect_base(match)
        # The public site has a key page per alias and posts the form back here. The ticket rides in the
        # fragment, so it never reaches that site's logs.
        byok_link: Final = f"{site}/{_server_label(match)}/#{form}" if site else f"{base_url}/v1/mcp/oauth/authorize?{form}"
        return _reply(f"Open this link in a browser and enter the key (valid {valid}): {byok_link}")
    # No redirect_uri: the upstream returns to {public site or gateway}/callback, which /authorize
    # derives itself; a gateway URL in a link that opens on the public site would only mislead.
    query: Final = urlencode({"ticket": ticket, "client_id": _server_label(match), "state": "connect"})
    link: Final = f"{public_connect_base(match) or base_url}/{_server_label(match)}/authorize?{query}"
    return _reply(f"Open this link in a browser and sign in (valid {valid}): {link}")
