"""The billing line goes to subscription tokens only, never to Console API keys."""

import asyncio
import copy
import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "anthropic_oauth_identity.py"
_spec = importlib.util.spec_from_file_location("anthropic_oauth_identity", _PATH)
identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(identity)

BILLING = {"type": "text", "text": identity._BILLING_HEADER_TEXT}
PROMPT = {"type": "text", "text": "You are Hermes."}
USER = {"role": "user", "content": "hi"}


def _run(kwargs):
    return asyncio.run(identity.proxy_handler_instance.async_pre_call_deployment_hook(kwargs, None))


@pytest.mark.parametrize(
    "request_fields, expected",
    [
        ({"system": [BILLING, PROMPT], "messages": [USER]}, {"system": [PROMPT], "messages": [USER]}),
        ({"system": [BILLING], "messages": [USER]}, {"messages": [USER]}),
        (
            {"messages": [{"role": "system", "content": [BILLING, PROMPT]}, USER]},
            {"messages": [{"role": "system", "content": [PROMPT]}, USER]},
        ),
        ({"messages": [{"role": "system", "content": [BILLING]}, USER]}, {"messages": [USER]}),
    ],
)
def test_api_key_drops_billing_line_without_touching_the_original(request_fields, expected):
    kwargs = {"api_key": "sk-ant-api03-x", **request_fields}
    before = copy.deepcopy(kwargs)
    assert _run(kwargs) == {"api_key": "sk-ant-api03-x", **expected}
    assert kwargs == before


def test_subscription_token_keeps_billing_line():
    assert _run({"api_key": "sk-ant-oat01-x", "system": [BILLING, PROMPT], "messages": [USER]}) is None


def test_other_provider_is_untouched():
    assert _run({"api_key": "sk-or-v1-x", "messages": [{"role": "system", "content": [BILLING]}, USER]}) is None
