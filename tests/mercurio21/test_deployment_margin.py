import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import litellm
import pytest
from pydantic import ValidationError

from litellm.cost.shared.deployment_margin import CostMargin, deployment_margin, parse_margin, with_margin
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.management_endpoints.model_management_endpoints import update_db_model
from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo, updateDeployment

IMAGE = "data:image/png;base64,AAAA"
FLUX, GROK, CHAT = (
    "openrouter/black-forest-labs/flux-3-image-klein",
    "openrouter/x-ai/grok-imagine-image-2.0",
    "openrouter/openai/gpt-4o",
)


class Upstream(BaseHTTPRequestHandler):
    """OpenRouter that reports a price of $0.04 for everything."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        usage = {"prompt_tokens": 3, "completion_tokens": 10, "total_tokens": 13, "cost": 0.04}
        if "chat" in self.path:
            message = {
                "role": "assistant",
                "content": "hi",
                "images": [{"type": "image_url", "image_url": {"url": IMAGE}}],
            }
            choice = {"index": 0, "finish_reason": "stop", "message": message}
            answer = {"id": "c", "object": "chat.completion", "created": 1, "model": "m", "choices": [choice]}
        else:
            answer = {"created": 1, "data": [{"b64_json": "AAAA"}]}
        body = json.dumps({**answer, "usage": usage}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def base():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/api/v1"
    server.shutdown()


@pytest.fixture(scope="module")
def loop():
    """One loop for all calls: LiteLLM's logging worker stays on the loop it started on."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


class Recorder(CustomLogger):
    def __init__(self):
        super().__init__()
        self.payloads = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.payloads.append(kwargs["standard_logging_object"])


# LiteLLM keeps one logger per class, so all calls share it
RECORDER = Recorder()


def call(monkeypatch, loop, base, model, margin, provider_margin=None, **params):
    recorder = RECORDER
    recorder.payloads.clear()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "cost_margin_config", provider_margin or {})
    info = {"id": f"{model}-{margin}-{params}", **({} if margin is None else {"cost_margin": margin})}
    params = {"model": model, "api_key": "k", "api_base": base, **params}

    async def run():
        router = litellm.Router(model_list=[{"model_name": "m", "litellm_params": params, "model_info": info}])
        if model == CHAT:
            response = await router.acompletion(model="m", messages=[{"role": "user", "content": "x"}])
        else:
            response = await router.aimage_generation(model="m", prompt="p")
        for _ in range(50):
            if recorder.payloads:
                break
            await asyncio.sleep(0.1)
        return response

    response = loop.run_until_complete(run())
    assert len(recorder.payloads) == 1
    payload = recorder.payloads[0]
    # the cost the caller sees in the headers is the one that is logged and billed
    assert response._hidden_params["response_cost"] == pytest.approx(payload["response_cost"])
    return payload["response_cost"], payload["cost_breakdown"]


@pytest.mark.parametrize("provider_margin", [None, {"openrouter": 1.0}])
@pytest.mark.parametrize("model", [FLUX, CHAT])
def test_margin_applies_once_to_the_cost_the_provider_reported(monkeypatch, loop, base, model, provider_margin):
    cost, breakdown = call(monkeypatch, loop, base, model, 0.5, provider_margin)
    assert cost == pytest.approx(0.06)
    assert breakdown["original_cost"] == pytest.approx(0.04)
    assert breakdown["margin_percent"] == 0.5
    assert breakdown["margin_total_amount"] == pytest.approx(0.02)
    assert breakdown["total_cost"] == pytest.approx(0.06)


def test_margin_applies_to_a_price_set_on_the_deployment(monkeypatch, loop, base):
    assert call(monkeypatch, loop, base, GROK, None, output_cost_per_image=0.01)[0] == pytest.approx(0.01)
    assert call(monkeypatch, loop, base, GROK, 0.5, output_cost_per_image=0.01)[0] == pytest.approx(0.015)


def test_margin_replaces_the_provider_margin_on_a_computed_price(monkeypatch, loop, base):
    prices = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.001}
    provider = {"openrouter": 1.0}
    assert call(monkeypatch, loop, base, CHAT, None, provider, **prices)[0] == pytest.approx(0.026)
    assert call(monkeypatch, loop, base, CHAT, 0.5, provider, **prices)[0] == pytest.approx(0.0195)
    assert call(monkeypatch, loop, base, CHAT, 0, provider, **prices)[0] == pytest.approx(0.013)


@pytest.mark.parametrize("model", [FLUX, CHAT])
def test_a_deployment_without_margin_costs_what_it_did(monkeypatch, loop, base, model):
    cost, breakdown = call(monkeypatch, loop, base, model, None)
    assert cost == pytest.approx(0.04) and "margin_percent" not in breakdown


def test_fixed_amount_is_added_and_a_free_call_stays_free():
    margin = CostMargin(percentage=0.5, fixed_amount=0.001)
    assert with_margin(0.04, margin).cost == pytest.approx(0.061)
    assert with_margin(0.0, margin).cost == 0.0


@pytest.mark.parametrize("bad", [-0.1, 11, "0.5", True, {}, {"percent": 0.5}, {"fixed_amount": -1}, float("nan")])
def test_a_bad_margin_is_refused_when_the_model_is_saved(bad):
    with pytest.raises(ValidationError):
        ModelInfo(id="a", cost_margin=bad)
    assert parse_margin(bad) is None


def test_the_margin_is_read_from_either_metadata():
    info = {"model_info": {"cost_margin": 0.5}}
    assert deployment_margin({"metadata": info}) == deployment_margin({"litellm_metadata": info, "metadata": None})
    assert deployment_margin({"metadata": {"model_info": {}}}) is None and deployment_margin(None) is None


@pytest.mark.parametrize("patch, stored", [({"cost_margin": 1.0}, 1.0), ({"cost_margin": None}, None), ({}, 0.5)])
def test_the_margin_is_saved_and_only_an_explicit_null_clears_it(patch, stored):
    row = Deployment("m", LiteLLM_Params(model=FLUX), ModelInfo(id="a", cost_margin=0.5))
    updated = update_db_model(row, updateDeployment(model_info=ModelInfo(id="a", **patch)))
    assert json.loads(updated["model_info"]).get("cost_margin") == stored
