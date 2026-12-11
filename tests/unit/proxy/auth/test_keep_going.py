from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.keep_going import is_budget_refusal, keep_going_auth, presented_virtual_key

LLM_ROUTE: Final = "/v1/chat/completions"


def _refusal(entity_id: str = "main") -> litellm.BudgetExceededError:
    return litellm.BudgetExceededError(current_cost=101.0, max_budget=100.0, entity_type="key", entity_id=entity_id)


def _main(metadata: Mapping[str, object], user_id: str | None = "leha") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(token="main-hash", key_alias="leha", user_id=user_id, metadata=dict(metadata))


def _extra(
    user_id: str | None = "leha", *, blocked: bool | None = None, expires: str | None = None
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        token="extra-hash", key_alias="leha-addons", user_id=user_id, blocked=blocked, expires=expires
    )


OPTED_IN: Final = {"extra_key_alias": "leha-addons", "keep_going_on_credits": True}


async def _run(
    refusal: Exception,
    main: UserAPIKeyAuth | None,
    extra: UserAPIKeyAuth | None,
    *,
    extra_budget_error: Exception | None = None,
    route: str = LLM_ROUTE,
) -> tuple[UserAPIKeyAuth, list[str]]:
    calls: Final[list[str]] = []

    async def load(alias: str) -> UserAPIKeyAuth | None:
        calls.append(f"load:{alias}")
        return extra

    async def check_budget(key: UserAPIKeyAuth) -> None:
        calls.append(f"budget:{key.key_alias}")
        if extra_budget_error is not None:
            raise extra_budget_error

    async def authorize(key: UserAPIKeyAuth) -> UserAPIKeyAuth:
        calls.append(f"authorize:{key.key_alias}")
        return key

    result: Final = await keep_going_auth(
        refusal,
        main_key=main,
        route=route,
        load_extra_key=load,
        check_extra_budget=check_budget,
        authorize=authorize,
    )
    return result, calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param({}, id="no_metadata"),
        pytest.param({"extra_key_alias": "leha-addons"}, id="flag_absent"),
        pytest.param({"extra_key_alias": "leha-addons", "keep_going_on_credits": False}, id="flag_off"),
        pytest.param({"keep_going_on_credits": True}, id="no_alias"),
        pytest.param({"extra_key_alias": "leha-addons", "keep_going_on_credits": "true"}, id="flag_not_bool"),
    ],
)
async def test_without_opt_in_the_original_refusal_is_raised(metadata: Mapping[str, object]) -> None:
    refusal: Final = _refusal()
    with pytest.raises(litellm.BudgetExceededError) as raised:
        await _run(refusal, _main(metadata), _extra())
    assert raised.value is refusal


@pytest.mark.asyncio
async def test_opted_in_key_continues_on_the_extra_key() -> None:
    extra: Final = _extra()
    result, calls = await _run(_refusal(), _main(OPTED_IN), extra)
    assert result is extra
    assert calls == ["load:leha-addons", "budget:leha-addons", "authorize:leha-addons"]


@pytest.mark.asyncio
async def test_a_coded_proxy_budget_refusal_also_swaps() -> None:
    refusal: Final = ProxyException(message="over", type=ProxyErrorTypes.budget_exceeded, param=None, code=402)
    result, _ = await _run(refusal, _main(OPTED_IN), _extra())
    assert result.key_alias == "leha-addons"


@pytest.mark.asyncio
async def test_extra_key_over_its_own_budget_raises_its_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "budget_exceeded_error_code", None, raising=False)
    extra_refusal: Final = _refusal("extra")
    with pytest.raises(ProxyException) as raised:
        await _run(_refusal(), _main(OPTED_IN), _extra(), extra_budget_error=extra_refusal)
    assert raised.value.type == ProxyErrorTypes.budget_exceeded
    assert raised.value.__cause__ is not None
    assert extra_refusal.message in raised.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("main_user", "extra_user"),
    [
        pytest.param("leha", "someone-else", id="other_user"),
        pytest.param("leha", None, id="extra_unowned"),
        pytest.param(None, None, id="main_unowned"),
    ],
)
async def test_extra_key_of_another_user_is_ignored(main_user: str | None, extra_user: str | None) -> None:
    refusal: Final = _refusal()
    with pytest.raises(litellm.BudgetExceededError) as raised:
        await _run(refusal, _main(OPTED_IN, user_id=main_user), _extra(user_id=extra_user))
    assert raised.value is refusal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(None, id="missing"),
        pytest.param(_extra(blocked=True), id="blocked"),
        pytest.param(_extra(expires="2000-01-01T00:00:00+00:00"), id="expired"),
    ],
)
async def test_unusable_extra_key_keeps_the_original_refusal(extra: UserAPIKeyAuth | None) -> None:
    refusal: Final = _refusal()
    with pytest.raises(litellm.BudgetExceededError) as raised:
        await _run(refusal, _main(OPTED_IN), extra)
    assert raised.value is refusal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refusal", "route"),
    [
        pytest.param(ProxyException(message="no", type=ProxyErrorTypes.auth_error, param=None, code=401), LLM_ROUTE,
                     id="not_a_budget_refusal"),
        pytest.param(_refusal(), "/key/info", id="management_route"),
    ],
)
async def test_other_failures_are_not_swapped(refusal: Exception, route: str) -> None:
    with pytest.raises(type(refusal)) as raised:
        await _run(refusal, _main(OPTED_IN), _extra(), route=route)
    assert raised.value is refusal


def test_budget_refusal_detection() -> None:
    assert is_budget_refusal(_refusal())
    assert is_budget_refusal(ProxyException(message="x", type=ProxyErrorTypes.budget_exceeded, param=None, code=402))
    assert not is_budget_refusal(ProxyException(message="x", type=ProxyErrorTypes.auth_error, param=None, code=401))


def test_presented_virtual_key_reads_the_first_sk_bearer() -> None:
    assert presented_virtual_key((None, "Bearer sk-main", "sk-other")) == "sk-main"
    assert presented_virtual_key(("", "Bearer eyJ.jwt.token")) is None
