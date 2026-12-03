"""Yandex Cloud service-account key -> IAM token for BYOK MCP servers.

A user stores the authorized key JSON of a service account once as the BYOK credential. On every call the
router swaps it for a short-lived IAM token (cached until shortly before expiry), so nothing expires by hand.
Any other stored credential is passed through untouched.
"""

import asyncio
import hashlib
import json
import time
from datetime import datetime
from typing import Final

import jwt

IAM_TOKENS_URL: Final = "https://iam.api.cloud.yandex.net/iam/v1/tokens"
_JWT_LIFETIME_SECONDS: Final = 3600
_REFRESH_MARGIN_SECONDS: Final = 600
_REQUIRED_FIELDS: Final = ("id", "service_account_id", "private_key")

_tokens: Final[dict[str, tuple[str, float]]] = {}
_locks: Final[dict[str, asyncio.Lock]] = {}


def parse_service_account_key(credential: str | None) -> dict[str, str] | None:
    """The key dict when ``credential`` is an authorized-key JSON, else None (a plain token, passed through)."""
    if not credential or not credential.lstrip().startswith("{"):
        return None
    try:
        key = json.loads(credential)
    except ValueError:
        return None
    if not isinstance(key, dict) or not all(isinstance(key.get(f), str) and key[f] for f in _REQUIRED_FIELDS):
        return None
    return {f: key[f] for f in _REQUIRED_FIELDS}


def build_assertion(key: dict[str, str], now: float) -> str:
    return jwt.encode(
        {"iss": key["service_account_id"], "aud": IAM_TOKENS_URL, "iat": int(now), "exp": int(now) + _JWT_LIFETIME_SECONDS},
        key["private_key"],
        algorithm="PS256",
        headers={"kid": key["id"]},
    )


async def _request_iam_token(assertion: str) -> tuple[str, float]:
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.llms.custom_http import httpxSpecialProvider

    response = await get_async_httpx_client(llm_provider=httpxSpecialProvider.MCP).post(IAM_TOKENS_URL, json={"jwt": assertion})
    response.raise_for_status()
    body = response.json()
    expires_at = datetime.fromisoformat(str(body["expiresAt"]).replace("Z", "+00:00")).timestamp()
    return str(body["iamToken"]), expires_at


async def resolve_credential(credential: str | None) -> str | None:
    """``Bearer <IAM token>`` for a service-account key, the credential unchanged otherwise."""
    key = parse_service_account_key(credential)
    if key is None:
        return credential
    cache_key: Final = hashlib.sha256(f"{key['id']}:{key['private_key']}".encode()).hexdigest()
    cached = _tokens.get(cache_key)
    if cached and cached[1] - _REFRESH_MARGIN_SECONDS > time.time():
        return f"Bearer {cached[0]}"
    async with _locks.setdefault(cache_key, asyncio.Lock()):
        cached = _tokens.get(cache_key)
        if cached and cached[1] - _REFRESH_MARGIN_SECONDS > time.time():
            return f"Bearer {cached[0]}"
        token, expires_at = await _request_iam_token(build_assertion(key, time.time()))
        _tokens[cache_key] = (token, expires_at)
        return f"Bearer {token}"
