"""claude_code deployments get the Claude Code request shape; the built-in anthropic provider is untouched."""

import asyncio
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

_PATH = Path(__file__).resolve().parents[2] / "claude_code.py"
_spec = importlib.util.spec_from_file_location("claude_code", _PATH)
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)

LINE = {"type": "text", "text": cc.BILLING_LINE}
PROMPT = {"type": "text", "text": "You are Hermes."}
USER = {"role": "user", "content": "hi"}


def _hook(kwargs, call_type="acompletion"):
    return asyncio.run(cc.proxy_handler_instance.async_pre_call_deployment_hook(kwargs, call_type))


@pytest.mark.parametrize("model, provider", [("claude_code/claude-x", None), ("claude-x", "claude_code")])
def test_both_deployment_forms_go_to_the_builtin_client(model, provider):
    out = _hook({"model": model, "custom_llm_provider": provider, "messages": [USER]})
    assert (out["model"], out["custom_llm_provider"]) == ("claude-x", "anthropic")


@pytest.mark.parametrize("model, provider", [("anthropic/claude-x", None), ("claude-x", "anthropic")])
def test_builtin_anthropic_is_untouched(model, provider):
    assert _hook({"model": model, "custom_llm_provider": provider, "messages": [USER]}) is None


@pytest.mark.parametrize(
    "system, expected",
    [(None, [LINE]), ("You are Hermes.", [LINE, PROMPT]), ([PROMPT], [LINE, PROMPT]), ([LINE, PROMPT], [LINE, PROMPT])],
)
def test_billing_line_is_its_own_first_block(system, expected):
    chat = [USER] if system is None else [{"role": "system", "content": system}, USER]
    assert _hook({"model": "claude_code/x", "messages": chat})["messages"] == [
        {"role": "system", "content": expected},
        USER,
    ]
    native = _hook({"model": "claude_code/x", "system": system, "messages": [USER]}, "anthropic_messages")
    assert (native["system"], native["messages"]) == (expected, [USER])


def test_reserved_tools_are_renamed_without_touching_the_original():
    request = {
        "model": "claude_code/x",
        "tools": [{"type": "function", "function": {"name": "skill_view"}}, {"name": "skills_list"}, {"name": "other"}],
        "tool_choice": {"type": "tool", "name": "skill_manage"},
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "skill_view"}}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "2", "name": "skill_view"}]},
        ],
    }
    before = copy.deepcopy(request)
    out = _hook(request, "anthropic_messages")
    assert request == before
    assert [t.get("name") or t["function"]["name"] for t in out["tools"]] == [
        "hermes_skill_view",
        "hermes_skills_list",
        "other",
    ]
    assert out["tool_choice"]["name"] == "hermes_skill_manage"
    assert out["messages"][0]["tool_calls"][0]["function"]["name"] == "hermes_skill_view"
    assert out["messages"][1]["content"][0]["name"] == "hermes_skill_view"


def test_names_are_restored_in_the_answer():
    def answer(field):
        return NS(choices=[NS(**{field: NS(tool_calls=[NS(function=NS(name="hermes_skill_view"))])})])

    async def run():
        async def chunks():
            yield answer("delta")

        whole = await cc.proxy_handler_instance.async_post_call_success_hook({}, None, answer("message"))
        parts = [c async for c in cc.proxy_handler_instance.async_post_call_streaming_iterator_hook(None, chunks(), {})]
        return whole.choices[0].message, parts[0].choices[0].delta

    assert [m.tool_calls[0].function.name for m in asyncio.run(run())] == ["skill_view", "skill_view"]
