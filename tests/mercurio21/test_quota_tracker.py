import asyncio
import importlib.util
import pathlib
import time
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("quota_tracker", pathlib.Path(__file__).parents[2] / "quota_tracker.py")
qt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qt)

CODEX = {
    "llm_provider-x-codex-primary-used-percent": "10",
    "llm_provider-x-codex-primary-reset-after-seconds": "60",
}


def test_anthropic():
    now = time.time()
    h = {
        "llm_provider-anthropic-ratelimit-unified-5h-utilization": "0.78",
        "llm_provider-anthropic-ratelimit-unified-5h-reset": str(int(now) + 3600),
        "llm_provider-anthropic-ratelimit-unified-7d-utilization": "0.10",
        "llm_provider-anthropic-ratelimit-unified-7d-reset": str(int(now) + 86400),
    }
    q = qt.parse_quota(h, now=now)
    assert q["provider"] == "anthropic"
    w = {x["label"]: x for x in q["windows"]}
    assert w["5h"]["used_pct"] == 78.0 and w["7d"]["used_pct"] == 10.0
    assert w["5h"]["resets_at"] == int(now) + 3600


def test_codex():
    h = {
        "llm_provider-x-codex-primary-used-percent": "42",
        "llm_provider-x-codex-primary-reset-after-seconds": "600",
        "llm_provider-x-codex-primary-window-minutes": "300",
        "llm_provider-x-codex-secondary-used-percent": "7",
        "llm_provider-x-codex-secondary-reset-after-seconds": "7200",
        "llm_provider-x-codex-secondary-window-minutes": "10080",
    }
    q = qt.parse_quota(h, now=1_000_000.0)
    assert q["provider"] == "chatgpt"
    w = {x["label"]: x for x in q["windows"]}
    assert w["5h"]["used_pct"] == 42.0 and w["5h"]["resets_at"] == 1_000_600
    assert w["7d"]["used_pct"] == 7.0


def test_no_quota_headers():
    assert qt.parse_quota({"llm_provider-content-type": "x"}, now=0) is None


def _tracker(t, writes):
    async def save(cred, q):
        writes.append((cred, q))

    return qt.QuotaTracker(save=save, clock=lambda: t["now"], resolve_cred=lambda kw: "cred-a")


def _kw(headers):
    return {"standard_logging_object": {"hidden_params": {"additional_headers": headers}}}


def test_callback_stores_and_throttles():
    writes, t = [], {"now": 1000.0}
    cb = _tracker(t, writes)
    asyncio.run(cb.async_log_success_event(_kw(dict(CODEX)), None, None, None))
    assert cb.state["cred-a"]["windows"][0]["used_pct"] == 10.0 and len(writes) == 1
    asyncio.run(cb.async_log_success_event(_kw(dict(CODEX)), None, None, None))  # same value
    assert len(writes) == 1
    t["now"] += 31
    changed = dict(CODEX, **{"llm_provider-x-codex-primary-used-percent": "11"})
    asyncio.run(cb.async_log_success_event(_kw(changed), None, None, None))
    assert len(writes) == 2


def test_response_hidden_params_fallback():
    writes, t = [], {"now": 1.0}
    cb = _tracker(t, writes)
    resp = SimpleNamespace(_hidden_params={"additional_headers": dict(CODEX)})
    asyncio.run(cb.async_log_success_event({}, resp, None, None))
    assert "cred-a" in cb.state


def test_no_headers_is_ignored():
    writes, t = [], {"now": 0}
    cb = _tracker(t, writes)
    asyncio.run(cb.async_log_success_event(_kw({}), None, None, None))
    assert cb.state == {} and writes == []


def test_load_keeps_fresher_memory():
    cb = _tracker({"now": 0}, [])
    cb.state["a"] = {"updated_at": 200, "windows": []}
    cb.load([("a", {"quota": {"updated_at": 100}}), ("b", {"quota": {"updated_at": 50}}), ("c", {}), ("d", None)])
    assert cb.state["a"]["updated_at"] == 200 and cb.state["b"]["updated_at"] == 50 and set(cb.state) == {"a", "b"}


def test_authorized(monkeypatch):
    import jwt
    from litellm.proxy import proxy_server as ps

    monkeypatch.setattr(ps, "master_key", "mk", raising=False)
    req = lambda h=None, c=None: SimpleNamespace(headers=h or {}, cookies=c or {})
    assert qt._authorized(req({"authorization": "Bearer mk"}))
    assert qt._authorized(req(c={"token": jwt.encode({}, "mk", algorithm="HS256")}))
    assert not qt._authorized(req())
    assert not qt._authorized(req({"authorization": "Bearer nope"}))
    assert not qt._authorized(req(c={"token": jwt.encode({}, "other", algorithm="HS256")}))


def test_page_is_frameable_by_same_origin_only():
    assert qt._FRAME_HEADERS["X-Frame-Options"] == "SAMEORIGIN"
    assert "frame-ancestors 'self'" in qt._FRAME_HEADERS["Content-Security-Policy"]
    assert "/quota" in qt._PAGE


def _codex(**kw):
    return {f"llm_provider-x-codex-{k.replace('_', '-')}": str(v) for k, v in kw.items()}


def test_codex_go_plan_single_30d_window():
    q = qt.parse_quota(_codex(plan_type="go", primary_used_percent=0, primary_window_minutes=43200,
                              primary_reset_after_seconds=2568092, secondary_used_percent=0,
                              secondary_window_minutes=0, secondary_reset_after_seconds=0), now=1000.0)
    assert q["plan"] == "go"
    assert [(w["label"], w["resets_at"]) for w in q["windows"]] == [("30d", 1000 + 2568092)]


def test_codex_plus_plan_keeps_5h_and_7d():
    q = qt.parse_quota(_codex(plan_type="plus", primary_used_percent=18, primary_window_minutes=300,
                              primary_reset_after_seconds=60, secondary_used_percent=4,
                              secondary_window_minutes=10080, secondary_reset_after_seconds=600), now=0.0)
    assert [(w["label"], w["used_pct"]) for w in q["windows"]] == [("5h", 18.0), ("7d", 4.0)]


def test_codex_plan_without_time_windows_is_still_reported():
    q = qt.parse_quota(_codex(plan_type="ultra"), now=5.0)
    assert q == {"provider": "chatgpt", "windows": [], "updated_at": 5, "plan": "ultra"}


def test_anthropic_reports_only_present_windows():
    q = qt.parse_quota({"anthropic-ratelimit-unified-7d-utilization": "0.5",
                        "anthropic-ratelimit-unified-7d-reset": "99"}, now=0.0)
    assert [(w["label"], w["used_pct"]) for w in q["windows"]] == [("7d", 50.0)]


def test_codex_ultra_weekly_only_no_5h():
    q = qt.parse_quota(_codex(plan_type="ultra", primary_used_percent=12, primary_window_minutes=10080,
                              primary_reset_after_seconds=600), now=0.0)
    assert [(w["label"], w["used_pct"]) for w in q["windows"]] == [("7d", 12.0)]


def test_codex_arbitrary_window_and_unknown_length_not_guessed():
    q = qt.parse_quota(_codex(primary_used_percent=1, primary_window_minutes=4320,
                              secondary_used_percent=2), now=0.0)
    assert [w["label"] for w in q["windows"]] == ["3d", "лимит"]
