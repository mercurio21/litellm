import asyncio
import base64
import importlib.util
import os
import pathlib
import time
from types import SimpleNamespace

import httpx
import litellm
import pytest
from fastapi import HTTPException

spec = importlib.util.spec_from_file_location(
    "openrouter_video", pathlib.Path(__file__).parents[2] / "openrouter_video.py"
)
ov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ov)

CLIP = "data:video/mp4;base64," + base64.b64encode(b"clip").decode()
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
LOG = SimpleNamespace(litellm_params={})


def video(url):
    return {"type": "video_url", "video_url": {"url": url}}


@pytest.fixture(autouse=True)
def tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(ov.tempfile, "gettempdir", lambda: str(tmp_path))


def test_create_body_keeps_mixed_references_and_drops_unknown_fields():
    params = ov.video_config.map_openai_params(
        {"seconds": "5", "task": "edit", "input_references": [video("https://x/a.mp4"), IMAGE], "previous_job_id": "j"},
        "alibaba/happywan",
        True,
    )
    body, files, url = ov.video_config.transform_video_create_request(
        "alibaba/happywan", "p", "https://or/videos", params, None, {}
    )
    assert body == {
        "model": "alibaba/happywan",
        "prompt": "p",
        "duration": 5,
        "task": "edit",
        "input_references": [video("https://x/a.mp4"), IMAGE],
    }
    assert files == [] and url == "https://or/videos"


@pytest.mark.parametrize(
    "job, status, cost",
    [
        ({"status": "in_progress"}, "in_progress", 0.0),
        ({"status": "completed", "usage": {"cost": 0.5}}, "completed", 0.5),
        ({"status": "expired", "usage": {"cost": 0.5}}, "failed", 0.0),
    ],
)
def test_only_a_completed_job_is_charged(job, status, cost):
    response = httpx.Response(200, json={"id": "job", **job})
    result = ov.video_config.transform_video_status_retrieve_response(response, LOG)
    assert result.status == status and result.hidden_params["response_cost"] == cost
    assert (result.error is not None) == (status == "failed")


def test_margin_is_charged_and_the_provider_price_is_kept(monkeypatch):
    monkeypatch.setattr(litellm, "cost_margin_config", {"openrouter_video": 1.0})
    response = httpx.Response(200, json={"id": "job", "status": "completed", "usage": {"cost": 0.5}})
    result = ov.video_config.transform_video_status_retrieve_response(response, LOG)
    assert result.hidden_params["response_cost"] == 1.0
    assert result.usage["provider_reported_cost_usd"] == 0.5


def test_deployment_margin_replaces_the_provider_one(monkeypatch):
    monkeypatch.setattr(litellm, "cost_margin_config", {"openrouter_video": 3.0})
    log = SimpleNamespace(litellm_params={"litellm_metadata": {"model_info": {"cost_margin": 1.0}}})
    response = httpx.Response(200, json={"id": "job", "status": "completed", "usage": {"cost": 0.5}})
    result = ov.video_config.transform_video_status_retrieve_response(response, log)
    assert result.hidden_params["response_cost"] == 1.0
    assert result.usage["provider_reported_cost_usd"] == 0.5


def test_unexpected_answer_is_a_502():
    with pytest.raises(ov.OpenRouterException) as e:
        ov.video_config.transform_video_status_retrieve_response(httpx.Response(200, json={"id": "job"}), LOG)
    assert e.value.status_code == 502


def test_inline_clip_becomes_a_public_url_and_the_rest_is_kept():
    refs = asyncio.run(ov.publish_clips([video(CLIP), IMAGE, video("https://x/a.mp4")], "https://router.test/"))
    assert refs[1:] == [IMAGE, video("https://x/a.mp4")]
    url = refs[0]["video_url"]["url"]
    assert url.startswith(f"https://router.test{ov.MEDIA_ROUTE}/")
    served = asyncio.run(ov.reference_clip(url.rsplit("/", 1)[1]))
    assert pathlib.Path(served.path).read_bytes() == b"clip" and served.media_type == "video/mp4"


@pytest.mark.parametrize("url, base", [(CLIP, None), ("data:text/html;base64,AAAA", "b"), (CLIP + "@", "b")])
def test_bad_inline_clip_is_refused(url, base):
    with pytest.raises(HTTPException) as e:
        asyncio.run(ov.publish_clips([video(url)], base))
    assert e.value.status_code == 400


def test_expired_and_foreign_names_are_not_served():
    name = ov.store_clip(CLIP)
    old = time.time() - ov.TTL - 1
    os.utime(ov.media_dir() / name, (old, old))
    for bad in (name, "../../etc/passwd"):
        with pytest.raises(HTTPException) as e:
            asyncio.run(ov.reference_clip(bad))
        assert e.value.status_code == 404
    ov.drop_expired()
    assert not (ov.media_dir() / name).exists()


WAN = {
    "supported_durations": [2, 45],
    "pricing_skus": {
        "duration_seconds_480p": "0.05",
        "duration_seconds_1080p": "0.2",
        "input_video_seconds_480p": "0.05",
        "input_video_seconds_1080p": "0.2",
    },
}
FLUX = {
    "supported_durations": [5, 20],
    "pricing_skus": {
        "cents_per_second_output_low_720p": "10",
        "cents_per_second_reference_high_720p": "13",
        "cents_per_second_output_high_4k": "41",
        "cents_per_second_reference_high_4k": "44",
    },
}
HEYGEN = {"supported_durations": [5, 30], "pricing_skus": {"duration_seconds_2k": "0.075", "reference_input_images": "0.04"}}


@pytest.mark.parametrize(
    "entry, request_, cost",
    [
        (WAN, {"duration": 2, "resolution": "480p"}, 0.1),
        (WAN, {"seconds": "2", "resolution": "480p"}, 0.1),
        (WAN, {}, 45 * 0.2),
        (WAN, {"duration": 2, "size": "854x480"}, 2 * 0.2),
        (WAN, {"duration": 2, "resolution": "480p", "input_references": [video("https://x/a.mp4")]}, 2 * 0.05 + 45 * 0.05),
        (WAN, {"duration": 2, "resolution": "480p", "task": "edit", "input_references": [video("u")]}, 90 * 0.05),
        (FLUX, {"duration": 9, "resolution": "720p", "input_references": [IMAGE] * 4}, 9 * 0.13),
        (FLUX, {"duration": 20, "resolution": "4K"}, 20 * 0.41),
        (HEYGEN, {"duration": 5, "resolution": "2K", "input_references": [IMAGE, IMAGE]}, 5 * 0.075 + 2 * 0.04),
    ],
)
def test_max_job_cost_takes_what_is_left_open_at_its_most_expensive(entry, request_, cost):
    assert ov.max_job_cost(entry, request_) == pytest.approx(cost)


@pytest.mark.parametrize(
    "entry, request_",
    [
        ({"supported_durations": [5], "pricing_skus": {"video_tokens": "0.1"}}, {}),
        ({"supported_durations": [5], "pricing_skus": {"something_new": "1"}}, {}),
        ({"supported_durations": [5], "pricing_skus": {}}, {}),
        ({"supported_durations": None, "pricing_skus": {"duration_seconds": "1"}}, {}),
        (WAN, {"duration": 2, "resolution": "8k"}),
    ],
)
def test_a_job_the_catalog_cannot_bound_is_unpriced(entry, request_):
    with pytest.raises(ov.UnpricedVideo):
        ov.max_job_cost(entry, request_)


@pytest.mark.parametrize(
    "request_, fields",
    [
        ({}, {"duration": 5, "resolution": "768p"}),
        ({"duration": None, "resolution": "480p"}, {"duration": 5}),
        ({"seconds": "9", "size": "854x480"}, {}),
        ({"extra_body": {"duration": 9, "resolution": "2K"}}, {}),
        ({"task": "edit"}, {}),
    ],
)
def test_default_fields_fill_only_what_is_left_open(request_, fields):
    entry = {"supported_durations": [4, 5, 30], "supported_resolutions": ["480p", "768p", "1080p", "2K"]}
    assert ov.default_fields(entry, request_) == fields


def test_an_open_request_is_priced_and_sent_as_a_short_video(monkeypatch):
    entry = {**WAN, "supported_durations": [2, 5, 45], "supported_resolutions": ["480p", "1080p"]}

    async def catalog(_base):
        return {"alibaba/happywan": entry}

    monkeypatch.setattr(ov, "openrouter_catalog", catalog)
    monkeypatch.setattr(litellm, "cost_margin_config", {"openrouter_video": 1.0})
    deployment = {"litellm_params": {"model": "openrouter_video/alibaba/happywan"}}
    router = SimpleNamespace(get_model_list=lambda model_name, team_id: [deployment])
    data = {"model": "video/wan", "prompt": "p"}
    assert asyncio.run(ov.job_price_limit(data, router, None)) == pytest.approx(5 * 0.05 * 2)
    assert data["duration"] == 5 and data["resolution"] == "480p"


@pytest.mark.parametrize("model_info", [{"cost_margin": 1.0}, {"access_groups": ["videos"]}])
def test_hold_uses_the_margin_of_the_deployment_or_its_group(monkeypatch, model_info):
    async def catalog(_base):
        return {"alibaba/happywan": WAN}

    monkeypatch.setattr(ov, "openrouter_catalog", catalog)
    monkeypatch.setattr(litellm, "cost_margin_config", {"openrouter_video": 3.0})
    deployment = {"litellm_params": {"model": "openrouter_video/alibaba/happywan"}, "model_info": model_info}
    monkeypatch.setattr(litellm, "access_group_margin_config", {"videos": 1.0}, raising=False)
    router = SimpleNamespace(get_model_list=lambda model_name, team_id: [deployment])
    data = {"model": "video/wan", "prompt": "p", "duration": 2, "resolution": "480p"}
    assert asyncio.run(ov.job_price_limit(data, router, None)) == pytest.approx(2 * 0.05 * 2)


def test_reference_prices_count_only_with_references():
    assert ov.max_job_cost(FLUX, {"duration": 5, "resolution": "720p"}) == pytest.approx(5 * 0.10)


def test_catalog_lists_only_the_given_video_models_under_router_names(monkeypatch):
    async def catalog(_base):
        return {"alibaba/happywan": {"id": "alibaba/happywan", "supported_tasks": ["edit"]}}

    monkeypatch.setattr(ov, "openrouter_catalog", catalog)
    models = {"video/wan": "openrouter_video/alibaba/happywan", "chat": "openrouter/openai/gpt-4o"}
    router = SimpleNamespace(
        get_model_list=lambda model_name, team_id: [{"litellm_params": {"model": models[model_name]}}]
    )
    assert asyncio.run(ov.catalog_for(list(models), router, None)) == [{"id": "video/wan", "supported_tasks": ["edit"]}]