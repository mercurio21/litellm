import base64
import importlib.util
import pathlib

import pytest

_PATH = pathlib.Path(__file__).parents[4] / "litellm/proxy/mcp_server/connect_ticket.py"
_spec = importlib.util.spec_from_file_location("connect_ticket_under_test", _PATH)
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


@pytest.fixture(autouse=True)
def reversible_cipher(monkeypatch):
    monkeypatch.setattr(ct, "_encrypt", lambda v: base64.urlsafe_b64encode(v.encode()).decode())

    def _dec(v):
        try:
            return base64.urlsafe_b64decode(v.encode()).decode()
        except Exception:
            return None

    monkeypatch.setattr(ct, "_decrypt", _dec)


def test_valid_ticket_returns_owner():
    t = ct.seal_connect_ticket("u1", "srv", now=lambda: 1000)
    assert ct.open_connect_ticket(t, "srv", now=lambda: 1100) == "u1"


def test_expired_ticket_rejected():
    t = ct.seal_connect_ticket("u1", "srv", now=lambda: 1000)
    assert ct.open_connect_ticket(t, "srv", now=lambda: 1000 + ct.CONNECT_TICKET_TTL_SECONDS + 1) is None


def test_other_server_rejected():
    t = ct.seal_connect_ticket("u1", "srv", now=lambda: 1000)
    assert ct.open_connect_ticket(t, "other", now=lambda: 1001) is None


def test_garbage_and_wrong_prefix_rejected():
    assert ct.open_connect_ticket("nope", "srv") is None
    assert ct.open_connect_ticket(ct.CONNECT_TICKET_PREFIX + "###", "srv") is None
