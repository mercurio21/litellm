"""Self-serve billing state for a virtual key with a linked prepaid ("extra") key.

GET /billing/state                    the caller key's keep-going flag and its extra key's spend and balance
PATCH /billing/keep-going-on-credits  turn the caller key's keep-going flag on or off

Both act on the caller's own key only, never return tokens or hashes, and are not LLM routes, so an
over-budget key can still reach them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.proxy._types import CommonProxyErrors, UserAPIKeyAuth
from litellm.proxy.auth.keep_going import KEEP_GOING_ON_CREDITS, extra_key_alias
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

router: Final = APIRouter()


class ExtraKeyState(BaseModel):
    key_alias: str
    spend_usd: float
    max_budget_usd: float | None
    balance_usd: float | None


class BillingState(BaseModel):
    keep_going_on_credits: bool | None
    extra: ExtraKeyState | None


class KeepGoingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


class KeepGoingResponse(BaseModel):
    keep_going_on_credits: bool


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def _caller_token(auth: UserAPIKeyAuth) -> str | None:
    """The caller's own virtual key hash, or None for the master key and keyless callers."""
    if auth.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS:
        return None
    return auth.token or None


def _metadata(row: object) -> dict[str, object]:
    raw: Final = getattr(row, "metadata", None)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def _float(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


@router.get("/billing/state", tags=["billing"], response_model=BillingState)
async def billing_state(auth: UserAPIKeyAuth = Depends(user_api_key_auth)) -> BillingState | JSONResponse:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # proxy global

    token: Final = _caller_token(auth)
    if token is None:
        return _error(400, "virtual_key_required", "Call this endpoint with a virtual key.")
    if prisma_client is None:
        return _error(500, "no_db", CommonProxyErrors.db_not_connected_error.value)
    table: Final = prisma_client.db.litellm_verificationtoken
    caller: Final = await table.find_unique(where={"token": token})
    metadata: Final = _metadata(caller) if caller is not None else dict(auth.metadata or {})
    alias: Final = extra_key_alias(metadata)
    if alias is None:
        return BillingState(keep_going_on_credits=None, extra=None)
    keep_going: Final = metadata.get(KEEP_GOING_ON_CREDITS) is True
    extra_row: Final = await table.find_first(where={"key_alias": alias})
    owner: Final = getattr(caller, "user_id", None) if caller is not None else auth.user_id
    if extra_row is None or owner is None or getattr(extra_row, "user_id", None) != owner:
        verbose_proxy_logger.warning("billing state: extra key alias=%s missing or owned by another user", alias)
        return BillingState(keep_going_on_credits=keep_going, extra=None)
    spend: Final = _float(getattr(extra_row, "spend", None)) or 0.0
    max_budget: Final = _float(getattr(extra_row, "max_budget", None))
    return BillingState(
        keep_going_on_credits=keep_going,
        extra=ExtraKeyState(
            key_alias=alias,
            spend_usd=spend,
            max_budget_usd=max_budget,
            balance_usd=None if max_budget is None else max_budget - spend,
        ),
    )


@router.patch(
    "/billing/keep-going-on-credits",
    tags=["billing"],
    response_model=KeepGoingResponse,
)
async def set_keep_going_on_credits(
    body: KeepGoingRequest, auth: UserAPIKeyAuth = Depends(user_api_key_auth)
) -> KeepGoingResponse | JSONResponse:
    from litellm.proxy.auth.auth_checks import delete_cache_key_object  # noqa: PLC0415  # imports proxy globals
    from litellm.proxy.proxy_server import (  # noqa: PLC0415  # proxy globals
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    token: Final = _caller_token(auth)
    if token is None:
        return _error(400, "virtual_key_required", "Call this endpoint with a virtual key.")
    if prisma_client is None:
        return _error(500, "no_db", CommonProxyErrors.db_not_connected_error.value)
    table: Final = prisma_client.db.litellm_verificationtoken
    caller: Final = await table.find_unique(where={"token": token})
    if caller is None:
        return _error(404, "key_not_found", "The calling key was not found.")
    metadata: Final = _metadata(caller)
    if extra_key_alias(metadata) is None:
        return _error(409, "no_extra_key", "This key has no linked extra key (metadata.extra_key_alias).")
    updated: Final = {**metadata, KEEP_GOING_ON_CREDITS: body.enabled}
    await table.update(where={"token": token}, data={"metadata": json.dumps(updated, default=str)})
    await delete_cache_key_object(
        hashed_token=token, user_api_key_cache=user_api_key_cache, proxy_logging_obj=proxy_logging_obj
    )
    verbose_proxy_logger.info(
        "billing: key alias=%s set keep_going_on_credits=%s", getattr(caller, "key_alias", None), body.enabled
    )
    return KeepGoingResponse(keep_going_on_credits=body.enabled)
