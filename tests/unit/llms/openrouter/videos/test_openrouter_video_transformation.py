import asyncio
import json
import uuid

import httpx
import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.types.videos.utils import decode_video_id_with_provider, encode_video_id_with_provider

URL = "https://openrouter.ai/api/v1/videos"
MODEL = "openrouter/alibaba/happywan"
JOB = "gen-vid-1-abc"
VIDEO_ID = encode_video_id_with_provider(JOB, "openrouter", "alibaba/happywan")


class SpendCapture(CustomLogger):
    def __init__(self, call_id):
        super().__init__()
        self.call_id = call_id
        self.costs = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        if kwargs.get("litellm_call_id") == self.call_id:
            self.costs.append(kwargs["standard_logging_object"]["response_cost"])

    async def settle(self):
        await asyncio.sleep(0)
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    for name in ("api_key", "api_base", "openrouter_key"):
        monkeypatch.setattr(litellm, name, None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.fixture
def spend(monkeypatch):
    capture = SpendCapture(f"or-{uuid.uuid4()}")
    monkeypatch.setattr(litellm, "callbacks", [capture])
    return capture


def _pending(respx_mock):
    respx_mock.post(URL).mock(return_value=httpx.Response(202, json={"id": JOB, "status": "pending"}))


def _status(respx_mock, **job):
    respx_mock.get(f"{URL}/{JOB}").mock(return_value=httpx.Response(200, json={"id": JOB, **job}))


def test_create_sends_openrouter_json_including_video_reference_and_task(respx_mock):
    _pending(respx_mock)
    references = [{"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}]
    video = litellm.video_generation(
        model=MODEL,
        prompt="p",
        seconds="5",
        resolution="720p",
        input_references=references,
        extra_body={"task": "edit"},
    )
    request = respx_mock.calls.last.request
    assert request.headers["Authorization"] == "Bearer or-test"
    assert json.loads(request.content) == {
        "model": "alibaba/happywan",
        "prompt": "p",
        "duration": 5,
        "resolution": "720p",
        "input_references": references,
        "task": "edit",
    }
    assert video.status == "queued"
    assert decode_video_id_with_provider(video.id)["video_id"] == JOB


def test_input_reference_bytes_become_a_data_url(respx_mock):
    _pending(respx_mock)
    litellm.video_generation(model=MODEL, prompt="p", input_reference=b"\x89PNG\r\n\x1a\n0000")
    (item,) = json.loads(respx_mock.calls.last.request.content)["input_references"]
    assert item["image_url"]["url"].startswith("data:image/png;base64,")


def test_previous_job_id_is_refused():
    with pytest.raises(litellm.UnsupportedParamsError, match="previous_job_id"):
        litellm.video_generation(model=MODEL, prompt="p", extra_body={"previous_job_id": "someone-elses"})


@pytest.mark.asyncio
async def test_create_costs_nothing(respx_mock, spend):
    _pending(respx_mock)
    await litellm.avideo_generation(model=MODEL, prompt="p", seconds="5", litellm_call_id=spend.call_id)
    await spend.settle()
    assert spend.costs == [0.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "job, status, cost",
    [
        ({"status": "in_progress", "progress": 40}, "in_progress", 0.0),
        ({"status": "completed", "usage": {"cost": 0.5}}, "completed", 0.5),
        ({"status": "expired", "error": "too slow"}, "failed", 0.0),
    ],
)
async def test_status_reports_the_settled_cost_only_when_completed(respx_mock, spend, job, status, cost):
    _status(respx_mock, **job)
    video = await litellm.avideo_status(video_id=VIDEO_ID, litellm_call_id=spend.call_id)
    await spend.settle()
    assert video.status == status
    assert spend.costs == [cost]
    assert decode_video_id_with_provider(video.id)["model_id"] == "alibaba/happywan"


@pytest.mark.asyncio
async def test_content_download(respx_mock):
    respx_mock.get(f"{URL}/{JOB}/content").mock(return_value=httpx.Response(200, content=b"mp4"))
    assert await litellm.avideo_content(video_id=VIDEO_ID) == b"mp4"


def test_provider_error_keeps_status_and_message(respx_mock):
    respx_mock.post(URL).mock(return_value=httpx.Response(400, json={"error": {"message": "bad duration"}}))
    with pytest.raises(litellm.BadRequestError, match="bad duration"):
        litellm.video_generation(model=MODEL, prompt="p")
