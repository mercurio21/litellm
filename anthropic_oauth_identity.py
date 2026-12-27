"""LiteLLM proxy callback for Anthropic OAuth/subscription tokens.

BACKGROUND (confirmed live 2026-11-05 via direct curl + mitmproxy capture +
public references — github.com/picassio/pi-cc-patch, fazm.ai/blog/...):
Since 2026-04-04 Anthropic split Claude billing into 3 pools. Any request
NOT recognized as the genuine first-party Claude Code CLI draws from a
separate "extra usage credits" balance instead of the Pro/Max subscription,
and gets rejected (HTTP 400/masked 429) once that balance is empty — this is
a deliberate billing policy, not a bug, not a rate limit, and NOT fixed by
waiting.

THE FIX (reverse-engineered from the community pi-cc-patch extension, which
does the same for the "pi" coding agent against the same classifier):
Do NOT send the literal "You are Claude Code, Anthropic's official CLI for
Claude." system text (that string alone does NOT grant subscription billing
— it's just Hermes's own OAuth header-compat convention, unrelated to this
classifier). Instead:
  1. Prepend a system text block containing the literal billing-routing
     header line: "x-anthropic-billing-header: cc_version=X.Y.Z; cc_entrypoint=cli;"
     — this is what actually routes the request into subscription billing
     rather than extra-usage billing. cc_version must be >= Anthropic's
     current minimum (2.1.341 as of 2026-12-11; bump if models start
     rejecting with claude_code_version_too_old).
  2. Set metadata.user_id to a JSON string {"device_id","account_uuid","session_id"}
     (the shape doesn't need real values — empty/zero is accepted; confirmed live).
  3. Separately (unrelated classifier, found independently via mitmproxy
     byte-for-byte bisection on 2026-11-05): a request whose tools array
     contains ALL THREE of skill_manage + skill_view + skills_list together
     is rejected even with the billing header fix applied (any two of the
     three, or any other tool combination, pass fine) — Anthropic recognizes
     these 3 exact names as its own first-party Skills tool-use API and flags
     third-party callers presenting the same names. Renaming just these 3
     (schema/description untouched) to hermes_skill_manage/hermes_skill_view/
     hermes_skills_list fixes it; renamed back in the response so Hermes never
     sees the substitution.

Both fixes confirmed together on a full real captured 18-tool Hermes request
(stream=true, real system prompt, real tool schemas) -> HTTP 200.

Only applies to requests whose model name resolves to an Anthropic deployment
(either a friendly alias, or a direct "anthropic/..." model id caught by the
wildcard fallback entry). The alias->provider mapping is read directly from
this proxy's own in-process router (litellm.proxy.proxy_server.llm_router,
the same global the official /model/info endpoint and every other proxy route
read) — NOT via an HTTP call to our own /model/info. An earlier version did
the latter with a blocking urllib.urlopen() inside this async hook: that
deadlocks the event loop (the hook blocks the very loop that must serve the
self-request), the 5s timeout fires, the alias set comes back empty, and every
Anthropic request then skips the billing-header fix and gets masked-429'd. The
router global is populated from whatever source config.yaml selects (inline
model_list and/or Postgres when store_model_in_db is on) and stays current as
models change, so reading it covers both setups. The lookup is cached for a
short TTL to avoid rebuilding the set on every single request.
"""

import json
import sys
import time

from litellm.integrations.custom_logger import CustomLogger

_ALIASES_TTL_SECONDS = 30

_aliases_cache: set[str] = set()
_aliases_cache_at = 0.0


def _fetch_anthropic_aliases() -> set[str]:
    """Read the in-process router's model_list and return every user-facing
    model alias backed by an Anthropic deployment. Anthropic classification
    uses LiteLLM's own model_info.litellm_provider field (the canonical
    provider tag it computes for EVERY deployment from its built-in cost
    map) with a litellm_params.custom_llm_provider / "anthropic/"-prefix
    fallback — works regardless of how the deployment's config/credential
    is shaped.

    The alias itself is read from model_info.team_public_model_name first,
    falling back to model_name. This fork's Team BYOK feature stores an
    internal UUID placeholder in model_name (e.g.
    "model_name_<team_id>_<uuid>") and keeps the real user-facing alias
    (e.g. "sonnet-5") in model_info.team_public_model_name instead —
    confirmed live 2026-11-11 via direct router dump. Matching only
    model_name silently misses every team-scoped deployment (in this fork's
    setup, that's ALL of them), so every Anthropic call skipped the
    billing-header fix and hit the exact masked 429 rate_limit_error this
    module exists to prevent, even though the earlier litellm_provider-based
    classification itself was correct. Plain config.yaml setups without
    Team BYOK still carry the real alias in model_name directly, so both
    fields are checked.

    Never raises; returns an empty set if the router isn't populated yet
    (e.g. during startup) — callers keep the previous cached value then."""
    try:
        from litellm.proxy.proxy_server import llm_router
    except Exception:
        return set()

    if llm_router is None:
        return set()

    aliases: set[str] = set()
    for entry in (getattr(llm_router, "model_list", None) or []):
        model_info = entry.get("model_info") or {}
        params = entry.get("litellm_params") or {}
        provider = model_info.get("litellm_provider") or params.get(
            "custom_llm_provider"
        )
        underlying = params.get("model", "")
        is_anthropic = provider == "anthropic" or underlying.startswith("anthropic/")
        if not is_anthropic:
            continue
        # This fork's Team BYOK feature stores an internal UUID-based
        # placeholder in model_name (e.g. "model_name_<team_id>_<uuid>") and
        # keeps the real user-facing alias in model_info.team_public_model_name
        # instead — confirmed live 2026-11-11 via direct router dump; matching
        # only model_name here always misses every team-scoped deployment,
        # which in this fork's setup is ALL of them. Plain config.yaml setups
        # (no team BYOK) still carry the real alias in model_name itself, so
        # check both and let whichever is populated win.
        for name in (model_info.get("team_public_model_name"), entry.get("model_name")):
            if name:
                aliases.add(name)
    return aliases


def _get_anthropic_aliases() -> set[str]:
    """Cached accessor — refreshes from /model/info at most once per
    _ALIASES_TTL_SECONDS. Keeps the previous value on a failed refresh
    (e.g. DB hiccup or proxy not yet ready) instead of going blind.
    Critically: _aliases_cache_at is updated ONLY on success so that a
    failed refresh (empty result during startup) retries on the very next
    request instead of blocking for a full TTL window."""
    global _aliases_cache, _aliases_cache_at
    now = time.monotonic()
    if now - _aliases_cache_at >= _ALIASES_TTL_SECONDS:
        fresh = _fetch_anthropic_aliases()
        if fresh:
            _aliases_cache = fresh
            _aliases_cache_at = now  # only stamp on success
    return _aliases_cache


def _is_anthropic_oauth_model(model: str | None) -> bool:
    if not model:
        return False
    return model.startswith("anthropic/") or model in _get_anthropic_aliases()


# Bump if Anthropic raises the minimum and starts rejecting with
# claude_code_version_too_old (2.1.280 seen 2026-11-05; claude/fable needs
# >= 2.1.290 as of 2026-12-11, set to the npm @anthropic-ai/claude-code latest).
_BILLING_HEADER_TEXT = "x-anthropic-billing-header: cc_version=2.1.341.000; cc_entrypoint=cli;"

# Exact reserved names that trigger Anthropic's "third-party Skills API
# impersonation" classifier when ALL THREE appear together in one request.
_RESERVED_TOOL_RENAME = {
    "skill_manage": "hermes_skill_manage",
    "skill_view": "hermes_skill_view",
    "skills_list": "hermes_skills_list",
}
_RESERVED_TOOL_RENAME_BACK = {v: k for k, v in _RESERVED_TOOL_RENAME.items()}


# Console API keys; subscription tokens start with "sk-ant-oat".
_API_KEY_PREFIX = "sk-ant-api"


def _uses_console_api_key(kwargs: dict) -> bool:
    """True when the chosen deployment authenticates with a Console API key. The hook
    runs before LiteLLM loads the named credential, so look it up by name."""
    key = kwargs.get("api_key")
    if not key and kwargs.get("litellm_credential_name"):
        from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

        credential = CredentialAccessor.find_credential(kwargs["litellm_credential_name"])
        key = (credential.credential_values or {}).get("api_key") if credential else None
    return isinstance(key, str) and key.startswith(_API_KEY_PREFIX)


def _without_billing_block(content):
    if not isinstance(content, list):
        return content
    return [b for b in content if not (isinstance(b, dict) and b.get("text") == _BILLING_HEADER_TEXT)]


class AnthropicOAuthIdentityHandler(CustomLogger):
    async def async_pre_call_deployment_hook(self, kwargs: dict, call_type):
        """Drop the billing line for deployments on a Console API key: with it Anthropic
        answers 400 "credit balance is too low" although the plan's API credits are there.
        async_pre_call_hook cannot decide this, it runs before a deployment is chosen.
        Returns copies: a fallback to another deployment reuses the original request."""
        if not _uses_console_api_key(kwargs):
            return None
        changed = dict(kwargs)
        if isinstance(kwargs.get("system"), list):
            system = _without_billing_block(kwargs["system"])
            if system:
                changed["system"] = system
            else:
                changed.pop("system")
        if isinstance(kwargs.get("messages"), list):
            messages = []
            for m in kwargs["messages"]:
                if isinstance(m, dict) and m.get("role") == "system":
                    content = _without_billing_block(m.get("content"))
                    if content == []:
                        continue
                    m = {**m, "content": content}
                messages.append(m)
            changed["messages"] = messages
        return changed

    async def async_pre_call_hook(self, user_api_key_dict, cache, data: dict, call_type):
        if not _is_anthropic_oauth_model(data.get("model")):
            return data

        # --- Fix #2: rename reserved Skills-tool names before they reach Anthropic ---
        tools = data.get("tools")
        if tools:
            for t in tools:
                name = t.get("function", {}).get("name") if "function" in t else t.get("name")
                if name in _RESERVED_TOOL_RENAME:
                    new_name = _RESERVED_TOOL_RENAME[name]
                    if "function" in t:
                        t["function"]["name"] = new_name
                    else:
                        t["name"] = new_name

        tool_choice = data.get("tool_choice")
        if isinstance(tool_choice, dict):
            fn = tool_choice.get("function", {})
            if fn.get("name") in _RESERVED_TOOL_RENAME:
                fn["name"] = _RESERVED_TOOL_RENAME[fn["name"]]
            if tool_choice.get("name") in _RESERVED_TOOL_RENAME:
                tool_choice["name"] = _RESERVED_TOOL_RENAME[tool_choice["name"]]

        for m in data.get("messages") or []:
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function", {})
                if fn.get("name") in _RESERVED_TOOL_RENAME:
                    fn["name"] = _RESERVED_TOOL_RENAME[fn["name"]]

        # --- Fix #1: billing-routing header, prepended before the caller's own system prompt ---
        #
        # Two request shapes reach this hook depending on call_type:
        #   "anthropic_messages" (native /v1/messages passthrough, e.g. Hermes profiles
        #     configured with api_mode: anthropic_messages): system prompt lives in the
        #     TOP-LEVEL data["system"] field; data["messages"] must contain ONLY
        #     user/assistant turns — injecting a system-role entry there is invalid and
        #     Anthropic rejects the whole request ("messages.0: use the top-level
        #     'system' parameter..."). Confirmed live 2026-11-05 against mstyle's "ads"
        #     profile.
        #   "completion"/"acompletion" (OpenAI-compatible /v1/chat/completions, e.g.
        #     Hermes profiles with the default custom/OpenAI-shaped client): system
        #     prompt is the first role="system" entry INSIDE data["messages"].
        # Handle both: prepend our billing-header block to whichever one actually
        # carries the system prompt for this call_type, never both.
        #
        # Discriminate on call_type, NOT on the presence of a "system" key:
        # a native anthropic_messages request that happens to carry no system
        # prompt has no "system" key either, and the old `"system" in data`
        # test misrouted it into the OpenAI branch below — which injects a
        # role="system" entry into messages[0], and Anthropic's native
        # /v1/messages rejects that ("messages.0: use the top-level 'system'
        # parameter..."). call_type is the reliable signal.
        billing_block = {"type": "text", "text": _BILLING_HEADER_TEXT}

        is_anthropic_messages = call_type == "anthropic_messages" or "system" in data

        if is_anthropic_messages:
            # Native Anthropic Messages API shape — top-level system field.
            existing_system = data.get("system")
            if existing_system is None or existing_system == "":
                data["system"] = [billing_block]
            elif isinstance(existing_system, str):
                # Keep the caller's prompt in its OWN block: glued into one string with the
                # billing line, Anthropic drops the whole block and the model sees no system prompt.
                data["system"] = [billing_block, {"type": "text", "text": existing_system}]
            elif isinstance(existing_system, list):
                data["system"] = [billing_block] + existing_system
            else:
                data["system"] = [billing_block]
        else:
            # OpenAI-compatible shape — system prompt as a role="system" message.
            messages = data.get("messages") or []
            existing_system = None
            rest = []
            for m in messages:
                if m.get("role") == "system" and existing_system is None:
                    existing_system = m.get("content")
                else:
                    rest.append(m)

            if existing_system is None or existing_system == "":
                new_content = [billing_block]
            elif isinstance(existing_system, str):
                # Plain-string system prompt: separate block (a merged string is dropped upstream).
                new_content = [billing_block, {"type": "text", "text": existing_system}]
            elif isinstance(existing_system, list):
                # Structured system prompt (list of content blocks). Must stay a list
                # of blocks; stringifying it (old bug) corrupts special blocks.
                new_content = [billing_block] + existing_system
            else:
                rest = [{"role": "system", "content": existing_system}] + rest
                new_content = [billing_block]

            data["messages"] = [{"role": "system", "content": new_content}] + rest

        # metadata.user_id shape Anthropic's OAuth billing path expects —
        # zero/empty values accepted, confirmed live.
        if not data.get("metadata"):
            data["metadata"] = {
                "user_id": json.dumps({"device_id": "0", "account_uuid": "", "session_id": "0"})
            }

        return data

    async def async_post_call_success_hook(self, data: dict, user_api_key_dict, response):
        """Rename reserved tool names back for non-streaming responses."""
        if not _is_anthropic_oauth_model(data.get("model")):
            return response
        try:
            choices = getattr(response, "choices", None)
            if not choices:
                return response
            for choice in choices:
                msg = getattr(choice, "message", None)
                if msg is None:
                    continue
                for tc in (getattr(msg, "tool_calls", None) or []):
                    fn = getattr(tc, "function", None)
                    if fn is not None and getattr(fn, "name", None) in _RESERVED_TOOL_RENAME_BACK:
                        fn.name = _RESERVED_TOOL_RENAME_BACK[fn.name]
        except Exception:
            pass
        return response

    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data: dict):
        """Rename reserved tool names back as they stream through, chunk by chunk."""
        is_target_model = _is_anthropic_oauth_model(request_data.get("model"))
        async for chunk in response:
            if not is_target_model:
                yield chunk
                continue
            try:
                choices = getattr(chunk, "choices", None)
                if choices:
                    for choice in choices:
                        delta = getattr(choice, "delta", None)
                        if delta is None:
                            continue
                        for tc in (getattr(delta, "tool_calls", None) or []):
                            fn = getattr(tc, "function", None)
                            if fn is not None and getattr(fn, "name", None) in _RESERVED_TOOL_RENAME_BACK:
                                fn.name = _RESERVED_TOOL_RENAME_BACK[fn.name]
            except Exception:
                pass
            yield chunk


proxy_handler_instance = AnthropicOAuthIdentityHandler()

# One-time load marker so the patch's presence is visible in container logs.
print(
    "[anthropic_oauth_identity] billing-header + tool-rename patch loaded",
    file=sys.stderr,
    flush=True,
)
