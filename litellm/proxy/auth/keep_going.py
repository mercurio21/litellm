""""Keep going on credits": when a virtual key's own budget refuses an LLM request, the router spends a linked
prepaid key instead, without the client ever seeing or switching keys.

The main key opts in through its metadata::

    {"extra_key_alias": "leha-addons", "keep_going_on_credits": true}

The extra key must belong to the same ``user_id``. Only key-level budgets are supported: a team ``max_budget``
shared by both keys refuses the extra key too.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import (
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    budget_exceeded_proxy_exception,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

if TYPE_CHECKING:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import PrismaClient

EXTRA_KEY_ALIAS: Final = "extra_key_alias"
KEEP_GOING_ON_CREDITS: Final = "keep_going_on_credits"
_VIRTUAL_KEY_PREFIX: Final = "sk-"

LoadKey = Callable[[str], Awaitable[UserAPIKeyAuth | None]]
Authorize = Callable[[UserAPIKeyAuth], Awaitable[UserAPIKeyAuth]]
CheckBudget = Callable[[UserAPIKeyAuth], Awaitable[None]]


def is_budget_refusal(error: BaseException) -> bool:
    return isinstance(error, litellm.BudgetExceededError) or (
        isinstance(error, ProxyException) and error.type == ProxyErrorTypes.budget_exceeded
    )


def extra_key_alias(metadata: Mapping[str, object] | None) -> str | None:
    alias: Final = (metadata or {}).get(EXTRA_KEY_ALIAS)
    return alias if isinstance(alias, str) and alias else None


def keeps_going(metadata: Mapping[str, object] | None) -> bool:
    return extra_key_alias(metadata) is not None and (metadata or {}).get(KEEP_GOING_ON_CREDITS) is True


def _unusable(extra: UserAPIKeyAuth) -> bool:
    if extra.blocked is True:
        return True
    expires: Final = extra.expires
    if isinstance(expires, str):
        try:
            parsed = datetime.fromisoformat(expires)
        except ValueError:
            return True
        expires_at = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    elif isinstance(expires, datetime):
        expires_at = expires if expires.tzinfo is not None else expires.replace(tzinfo=timezone.utc)
    else:
        return False
    return expires_at < datetime.now(timezone.utc)


async def keep_going_auth(
    refusal: Exception,
    *,
    main_key: UserAPIKeyAuth | None,
    route: str,
    load_extra_key: LoadKey,
    check_extra_budget: CheckBudget,
    authorize: Authorize,
) -> UserAPIKeyAuth:
    """The auth object to continue the request with after ``refusal``, or raise.

    Raises ``refusal`` unchanged unless it is a budget refusal on an LLM route for a main key that opted in and
    whose extra key exists for the same user. If the extra key is refused too, its refusal is raised instead."""
    if not is_budget_refusal(refusal) or main_key is None or not RouteChecks.is_llm_api_route(route=route):
        raise refusal
    metadata: Final = main_key.metadata
    alias: Final = extra_key_alias(metadata)
    if alias is None or not keeps_going(metadata):
        raise refusal
    extra: Final = await load_extra_key(alias)
    if extra is None or extra.token is None or extra.token == main_key.token:
        verbose_proxy_logger.warning("keep going on credits: extra key alias=%s not found", alias)
        raise refusal
    if main_key.user_id is None or extra.user_id != main_key.user_id:
        verbose_proxy_logger.warning(
            "keep going on credits: extra key alias=%s is not owned by the user of key alias=%s",
            alias,
            main_key.key_alias,
        )
        raise refusal
    if _unusable(extra):
        verbose_proxy_logger.warning("keep going on credits: extra key alias=%s is blocked or expired", alias)
        raise refusal
    try:
        await check_extra_budget(extra)
    except litellm.BudgetExceededError as extra_refusal:
        raise budget_exceeded_proxy_exception(extra_refusal) from refusal
    authorized: Final = await authorize(extra)
    verbose_proxy_logger.info(
        "keep going on credits: key alias=%s is over budget, spending extra key alias=%s",
        main_key.key_alias,
        alias,
    )
    return authorized


def presented_virtual_key(credentials: Sequence[str | None]) -> str | None:
    """The first ``sk-`` virtual key among the raw auth headers the request carried."""
    from litellm.proxy.auth.user_api_key_auth import get_bearer_token  # noqa: PLC0415  # imports this module

    for credential in credentials:
        if not credential:
            continue
        token = get_bearer_token(api_key=credential)
        if token.startswith(_VIRTUAL_KEY_PREFIX):
            return token
    return None


async def keep_going_on_credits(
    refusal: Exception,
    *,
    route: str,
    credentials: Sequence[str | None],
    parent_otel_span: object,
    authorize: Authorize,
) -> UserAPIKeyAuth:
    """`keep_going_auth` wired to the proxy's key store. Called by `user_api_key_auth` for any auth failure."""
    if not is_budget_refusal(refusal) or not RouteChecks.is_llm_api_route(route=route):
        raise refusal
    from litellm.proxy.auth.auth_checks import (  # noqa: PLC0415  # auth_checks imports the proxy globals
        virtual_key_max_budget_check,
    )
    from litellm.proxy.proxy_server import (  # noqa: PLC0415  # proxy globals
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )
    from litellm.proxy.utils import hash_token  # noqa: PLC0415  # proxy utils import the proxy server

    presented: Final = presented_virtual_key(credentials)
    if presented is None or prisma_client is None:
        raise refusal
    main_key: Final = await _key_or_none(hash_token(presented), prisma_client, user_api_key_cache)

    async def load_extra_key(alias: str) -> UserAPIKeyAuth | None:
        row: Final = await prisma_client.db.litellm_verificationtoken.find_first(where={"key_alias": alias})
        token: Final = getattr(row, "token", None)
        if not isinstance(token, str):
            return None
        extra: Final = await _key_or_none(token, prisma_client, user_api_key_cache)
        if extra is None:
            return None
        return extra.model_copy(
            update={
                "api_key": token,
                "user_role": extra.user_role or LitellmUserRoles.INTERNAL_USER,
                "via_virtual_key": True,
                "parent_otel_span": parent_otel_span,
            }
        )

    async def check_extra_budget(extra: UserAPIKeyAuth) -> None:
        await virtual_key_max_budget_check(valid_token=extra, proxy_logging_obj=proxy_logging_obj)

    return await keep_going_auth(
        refusal,
        main_key=main_key,
        route=route,
        load_extra_key=load_extra_key,
        check_extra_budget=check_extra_budget,
        authorize=authorize,
    )


async def _key_or_none(
    hashed_token: str, prisma_client: PrismaClient, user_api_key_cache: UserApiKeyCache
) -> UserAPIKeyAuth | None:
    from litellm.proxy.auth.auth_checks import get_key_object  # noqa: PLC0415  # auth_checks imports proxy globals

    try:
        return await get_key_object(
            hashed_token=hashed_token, prisma_client=prisma_client, user_api_key_cache=user_api_key_cache
        )
    except Exception as e:  # noqa: BLE001  # a missing key means "no swap", never a new error
        verbose_proxy_logger.debug("keep going on credits: key lookup failed: %s", type(e).__name__)
        return None


__all__ = [
    "EXTRA_KEY_ALIAS",
    "KEEP_GOING_ON_CREDITS",
    "extra_key_alias",
    "is_budget_refusal",
    "keep_going_auth",
    "keep_going_on_credits",
    "keeps_going",
    "presented_virtual_key",
]
