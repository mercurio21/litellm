"""`claude_code/<model>`: Claude on a Pro/Max subscription token, as its own LiteLLM provider.

Anthropic bills a subscription token to the plan only when the request looks like Claude Code. This module
makes that change for `claude_code` deployments and hands the request to LiteLLM's own Anthropic client.
Deployments of the built-in `anthropic` provider (Console API keys) are not touched here: with the billing line
Anthropic answers them 400 "credit balance is too low". While anthropic_oauth_identity is still loaded it adds
the line by model alias, so a request may arrive here with it already in place.

What changes in the request:
- a first system block with the billing line, kept apart from the caller's prompt: glued into one block,
  Anthropic drops the prompt;
- the tool names skill_manage + skill_view + skills_list, refused when all three come together;
- metadata.user_id on /v1/messages.

It works per deployment, after the router has chosen one, and on copies: a fallback to another provider
starts from the caller's original request.
"""

import json

from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_llm import CustomLLM

PROVIDER = "claude_code"

# Raise when Anthropic answers claude_code_version_too_old (npm: @anthropic-ai/claude-code, latest).
BILLING_LINE = "x-anthropic-billing-header: cc_version=2.1.341.000; cc_entrypoint=cli;"
USER_ID = json.dumps({"device_id": "0", "account_uuid": "", "session_id": "0"})

RENAME = {name: f"hermes_{name}" for name in ("skill_manage", "skill_view", "skills_list")}
RENAME_BACK = {new: old for old, new in RENAME.items()}


def _renamed(item):
    """A copy of a tool, tool_choice or tool call with a reserved name replaced."""
    if not isinstance(item, dict):
        return item
    if isinstance(item.get("function"), dict) and item["function"].get("name") in RENAME:
        return {**item, "function": {**item["function"], "name": RENAME[item["function"]["name"]]}}
    if item.get("name") in RENAME:
        return {**item, "name": RENAME[item["name"]]}
    return item


def _message(message):
    if not isinstance(message, dict):
        return message
    changed = dict(message)
    if isinstance(message.get("tool_calls"), list):
        changed["tool_calls"] = [_renamed(call) for call in message["tool_calls"]]
    if isinstance(message.get("content"), list):
        changed["content"] = [
            _renamed(b) if isinstance(b, dict) and b.get("type") == "tool_use" else b for b in message["content"]
        ]
    return changed


def _system(content) -> list:
    line = {"type": "text", "text": BILLING_LINE}
    if not content:
        return [line]
    blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
    return blocks if blocks[0] == line else [line, *blocks]


def is_claude_code(kwargs) -> bool:
    return kwargs.get("custom_llm_provider") == PROVIDER or str(kwargs.get("model") or "").startswith(f"{PROVIDER}/")


def as_claude_code(kwargs: dict, native: bool) -> dict:
    """The request as Claude Code would send it, addressed to the built-in Anthropic client."""
    changed = {
        **kwargs,
        "model": kwargs["model"].removeprefix(f"{PROVIDER}/"),
        "custom_llm_provider": "anthropic",
        "messages": [_message(m) for m in kwargs.get("messages") or []],
    }
    if kwargs.get("tools"):
        changed["tools"] = [_renamed(t) for t in kwargs["tools"]]
    if kwargs.get("tool_choice"):
        changed["tool_choice"] = _renamed(kwargs["tool_choice"])
    if native:
        changed["system"] = _system(kwargs.get("system"))
        changed["metadata"] = kwargs.get("metadata") or {"user_id": USER_ID}
        return changed
    messages = changed["messages"]
    at = next((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "system"), None)
    first = {"role": "system"} if at is None else messages.pop(at)
    changed["messages"] = [{**first, "content": _system(first.get("content"))}, *messages]
    return changed


def _restore(choices, field: str) -> None:
    for choice in choices or []:
        for call in getattr(getattr(choice, field, None), "tool_calls", None) or []:
            function = getattr(call, "function", None)
            if getattr(function, "name", None) in RENAME_BACK:
                function.name = RENAME_BACK[function.name]


class ClaudeCode(CustomLogger):
    async def async_pre_call_deployment_hook(self, kwargs, call_type):
        if not is_claude_code(kwargs):
            return None
        return as_claude_code(kwargs, native=getattr(call_type, "value", call_type) == "anthropic_messages")

    # The built-in provider never sees the hermes_* names, so for it these two change nothing.
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        _restore(getattr(response, "choices", None), "message")
        return response

    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        async for chunk in response:
            _restore(getattr(chunk, "choices", None), "delta")
            yield chunk


# config.yaml: custom_provider_map registers the name, callbacks does the work.
provider = CustomLLM()
proxy_handler_instance = ClaudeCode()
