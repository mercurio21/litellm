import json
import types
from collections.abc import Iterator, Mapping
from typing import Final
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import litellm.proxy.proxy_server as ps
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth import auth_checks
from litellm.proxy.proxy_server import app

MAIN: Final = UserAPIKeyAuth(
    token="main-hash", api_key="main-hash", key_alias="leha", user_id="leha", user_role=LitellmUserRoles.INTERNAL_USER
)


def _row(**fields: object) -> types.SimpleNamespace:
    return types.SimpleNamespace(**fields)


class _Table:
    def __init__(self, rows: Mapping[str, types.SimpleNamespace]) -> None:
        self.rows = dict(rows)
        self.updates: list[tuple[Mapping[str, object], Mapping[str, object]]] = []
        self.find_unique = AsyncMock(side_effect=self._find_unique)
        self.find_first = AsyncMock(side_effect=self._find_first)
        self.update = AsyncMock(side_effect=self._update)

    async def _find_unique(self, *, where: Mapping[str, object]) -> types.SimpleNamespace | None:
        return self.rows.get(str(where["token"]))

    async def _find_first(self, *, where: Mapping[str, object]) -> types.SimpleNamespace | None:
        return next((row for row in self.rows.values() if row.key_alias == where["key_alias"]), None)

    async def _update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> types.SimpleNamespace:
        self.updates.append((where, data))
        return self.rows[str(where["token"])]


def _rows(main_metadata: object, *, extra_user: str = "leha", extra_max_budget: float | None = 5.0) -> dict:
    return {
        "main-hash": _row(token="main-hash", key_alias="leha", user_id="leha", metadata=main_metadata),
        "extra-hash": _row(
            token="extra-hash", key_alias="leha-addons", user_id=extra_user, spend=1.25, max_budget=extra_max_budget
        ),
    }


@pytest.fixture
def billing(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, dict, AsyncMock]]:
    state: Final[dict] = {"auth": MAIN, "table": _Table(_rows({}))}
    evict: Final = AsyncMock()
    monkeypatch.setattr(auth_checks, "delete_cache_key_object", evict)

    class _Db:
        @property
        def litellm_verificationtoken(self) -> _Table:
            return state["table"]

    monkeypatch.setattr(ps, "prisma_client", types.SimpleNamespace(db=_Db()))
    app.dependency_overrides[ps.user_api_key_auth] = lambda: state["auth"]
    yield TestClient(app), state, evict
    app.dependency_overrides.clear()


def test_state_without_extra_key_is_null(billing: tuple[TestClient, dict, AsyncMock]) -> None:
    client, state, _ = billing
    state["table"] = _Table(_rows({"other": 1}))
    response: Final = client.get("/billing/state")
    assert response.status_code == 200, response.text
    assert response.json() == {"keep_going_on_credits": None, "extra": None}


@pytest.mark.parametrize(
    ("metadata", "max_budget", "expected_flag", "expected_balance"),
    [
        pytest.param({"extra_key_alias": "leha-addons", "keep_going_on_credits": True}, 5.0, True, 3.75, id="on"),
        pytest.param(json.dumps({"extra_key_alias": "leha-addons"}), 5.0, False, 3.75, id="json_metadata_flag_absent"),
        pytest.param({"extra_key_alias": "leha-addons"}, None, False, None, id="unbounded_extra"),
    ],
)
def test_state_reports_extra_key_balance(
    billing: tuple[TestClient, dict, AsyncMock],
    metadata: object,
    max_budget: float | None,
    expected_flag: bool,
    expected_balance: float | None,
) -> None:
    client, state, _ = billing
    state["table"] = _Table(_rows(metadata, extra_max_budget=max_budget))
    response: Final = client.get("/billing/state")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "keep_going_on_credits": expected_flag,
        "extra": {
            "key_alias": "leha-addons",
            "spend_usd": 1.25,
            "max_budget_usd": max_budget,
            "balance_usd": expected_balance,
        },
    }
    assert "hash" not in response.text


def test_state_hides_another_users_extra_key(billing: tuple[TestClient, dict, AsyncMock]) -> None:
    client, state, _ = billing
    state["table"] = _Table(_rows({"extra_key_alias": "leha-addons"}, extra_user="mallory"))
    response: Final = client.get("/billing/state")
    assert response.json() == {"keep_going_on_credits": False, "extra": None}


@pytest.mark.parametrize("enabled", [True, False])
def test_toggle_merges_metadata_and_evicts_the_cached_key(
    billing: tuple[TestClient, dict, AsyncMock], enabled: bool
) -> None:
    client, state, evict = billing
    table: Final = _Table(_rows({"extra_key_alias": "leha-addons", "tags": ["x"]}))
    state["table"] = table
    response: Final = client.patch("/billing/keep-going-on-credits", json={"enabled": enabled})
    assert response.status_code == 200, response.text
    assert response.json() == {"keep_going_on_credits": enabled}
    ((where, data),) = table.updates
    assert where == {"token": "main-hash"}
    assert json.loads(str(data["metadata"])) == {
        "extra_key_alias": "leha-addons",
        "tags": ["x"],
        "keep_going_on_credits": enabled,
    }
    assert evict.await_args is not None
    assert evict.await_args.kwargs["hashed_token"] == "main-hash"


def test_toggle_without_extra_key_is_409(billing: tuple[TestClient, dict, AsyncMock]) -> None:
    client, state, evict = billing
    table: Final = _Table(_rows({}))
    state["table"] = table
    response: Final = client.patch("/billing/keep-going-on-credits", json={"enabled": True})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "no_extra_key"
    assert table.updates == []
    evict.assert_not_awaited()


@pytest.mark.parametrize(
    "auth",
    [
        pytest.param(
            UserAPIKeyAuth(api_key=LITELLM_PROXY_MASTER_KEY_ALIAS, user_role=LitellmUserRoles.PROXY_ADMIN),
            id="master_key",
        ),
        pytest.param(UserAPIKeyAuth(), id="no_key"),
    ],
)
@pytest.mark.parametrize(("method", "path"), [("GET", "/billing/state"), ("PATCH", "/billing/keep-going-on-credits")])
def test_master_key_and_keyless_callers_get_400(
    billing: tuple[TestClient, dict, AsyncMock], auth: UserAPIKeyAuth, method: str, path: str
) -> None:
    client, state, _ = billing
    state["auth"] = auth
    response: Final = client.request(method, path, json={"enabled": True} if method == "PATCH" else None)
    assert response.status_code == 400, response.text
