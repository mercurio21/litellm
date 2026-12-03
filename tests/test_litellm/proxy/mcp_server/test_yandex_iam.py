import asyncio
import json
import pathlib
import sys
import types

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

_spec_path = pathlib.Path(__file__).parents[4] / "litellm" / "proxy" / "mcp_server" / "yandex_iam.py"
yi = types.ModuleType("yandex_iam")
exec(compile(_spec_path.read_text(), str(_spec_path), "exec"), yi.__dict__)
sys.modules["yandex_iam"] = yi

_PRIVATE = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PEM = _PRIVATE.private_bytes(
    serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
).decode()
_KEY = json.dumps({"id": "ajekey", "service_account_id": "ajesa", "private_key": _PEM, "created_at": "x"})


def test_plain_credentials_pass_through():
    for plain in ("Bearer t1.abc", "AQVN-api-key", "", None, "{not json", json.dumps({"id": "x"})):
        assert asyncio.run(yi.resolve_credential(plain)) == plain


def test_assertion_is_ps256_with_key_id_and_audience():
    key = yi.parse_service_account_key(_KEY)
    assertion = yi.build_assertion(key, 1000.0)
    assert jwt.get_unverified_header(assertion) == {"alg": "PS256", "typ": "JWT", "kid": "ajekey"}
    claims = jwt.decode(assertion, _PRIVATE.public_key(), algorithms=["PS256"], audience=yi.IAM_TOKENS_URL, options={"verify_exp": False, "verify_iat": False})
    assert claims["iss"] == "ajesa" and claims["exp"] == 1000 + 3600


def test_token_is_exchanged_once_then_cached_and_refreshed_before_expiry(monkeypatch):
    calls = []
    expires = {"at": 10_000.0}

    async def fake_request(assertion):
        calls.append(assertion)
        return f"t1.token{len(calls)}", expires["at"]

    now = {"t": 1000.0}
    monkeypatch.setattr(yi, "_request_iam_token", fake_request)
    monkeypatch.setattr(yi.time, "time", lambda: now["t"])
    yi._tokens.clear()
    assert asyncio.run(yi.resolve_credential(_KEY)) == "Bearer t1.token1"
    assert asyncio.run(yi.resolve_credential(_KEY)) == "Bearer t1.token1"
    assert len(calls) == 1
    now["t"] = 10_000.0 - 599  # inside the refresh margin
    assert asyncio.run(yi.resolve_credential(_KEY)) == "Bearer t1.token2"
    assert len(calls) == 2
