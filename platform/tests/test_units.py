"""Unit tests for the inspection service and the guardrail helpers (no network, no LiteLLM proxy)."""
from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PLATFORM = HERE.parent
REPO = PLATFORM.parent
sys.path[:0] = [str(REPO), str(PLATFORM / "scorpion_service"), str(PLATFORM / "litellm")]

KEY = secrets.token_urlsafe(32)
os.environ.setdefault("SCORPION_LOG_HMAC_KEY", secrets.token_hex(32))

from fastapi.testclient import TestClient  # noqa: E402

import app as service  # noqa: E402


def _client(local_model: str | None = None) -> TestClient:
    settings = service.Settings.__new__(service.Settings)
    settings.service_key = KEY.encode()
    settings.policy_path = REPO / "oil_generic_v1.yaml"
    settings.local_model = local_model
    settings.lang = "ar"
    return TestClient(service.create_app(settings))


def _inspect(client: TestClient, texts: list[str], key: str = KEY):
    return client.post("/v1/inspect", headers={"X-Scorpion-Key": key},
                       json={"messages": [{"role": "user", "content": t} for t in texts]})


# ---------- service ----------

def test_service_rejects_wrong_or_missing_key():
    c = _client()
    assert _inspect(c, ["x"], key="wrong").status_code == 401
    assert c.post("/v1/inspect", json={"messages": [{"role": "user", "content": "x"}]}).status_code == 401


def test_service_requires_long_key(monkeypatch):
    monkeypatch.setenv("SCORPION_SERVICE_KEY", "short")
    with pytest.raises(RuntimeError):
        service.Settings()


def test_service_rejects_unknown_destination_and_oversized_input():
    c = _client()
    r = c.post("/v1/inspect", headers={"X-Scorpion-Key": KEY},
               json={"messages": [{"role": "user", "content": "x"}], "destination": "mars"})
    assert r.status_code == 422
    assert _inspect(c, ["a" * (service.MAX_TOTAL_CHARS + 1)]).status_code == 413


def test_healthz_reports_policy_without_secrets():
    body = _client().get("/healthz").json()
    assert body["status"] == "ok" and body["local_model"] is False
    assert KEY not in str(body)


def test_redact_numbers_placeholders_across_messages():
    r = _inspect(_client(), ["راسل a@example.com", "و b@example.com و a@example.com"]).json()
    assert r["action"] == "redact"
    assert r["restore_map"] == {"[EMAIL_1]": "a@example.com", "[EMAIL_2]": "b@example.com"}
    assert r["messages"][0] == "راسل [EMAIL_1]"
    assert r["messages"][1] == "و [EMAIL_2] و [EMAIL_1]"
    assert r["notice"]


def test_strongest_decision_wins_and_block_returns_nothing_to_send():
    r = _inspect(_client(), ["راسل a@example.com", "password: Hunter2SuperSecret!"]).json()
    assert r["action"] == "block"
    assert r["messages"] == [] and r["restore_map"] == {} and r["notice"] is None
    assert "لدغة العقرب" in r["message"]


def test_reroute_blocks_without_local_model_and_reroutes_with_one():
    text = ["سري\nملخص تقييم العطاءات للمناقصة"]
    r = _inspect(_client(), text).json()
    assert r["action"] == "block" and "نموذج محلي" in r["message"] and r["reroute_model"] is None
    r = _inspect(_client(local_model="local-7b"), text).json()
    assert r["action"] == "reroute_local" and r["reroute_model"] == "local-7b" and r["message"] is None


def test_service_log_carries_no_text(caplog):
    caplog.set_level("INFO", logger="scorpion.service")
    service.logger.addHandler(caplog.handler)
    try:
        _inspect(_client(), ["Send it to secret.person@example.com"])
    finally:
        service.logger.removeHandler(caplog.handler)
    out = caplog.text
    assert "scorpion.decision" in out
    assert "secret.person@example.com" not in out


# ---------- guardrail helpers ----------

pytest.importorskip("litellm")
import scorpion_guardrail as g  # noqa: E402


@pytest.mark.parametrize("buffer,ready,held", [
    ("hello world", "hello ", "world"),
    ("write to [EMA", "write to ", "[EMA"),
    ("write to [ EMAIL_1 ", "write to ", "[ EMAIL_1 "),
    ("done [EMAIL_1] ok.", "done [EMAIL_1] ok.", ""),
    ("call PHONE_", "call ", "PHONE_"),
    ("مرحبا ", "مرحبا ", ""),
    ("x" * 100, "x" * 100, ""),
])
def test_split_safe(buffer, ready, held):
    assert g.split_safe(buffer) == (ready, held)


def test_streaming_restore_survives_any_chunking():
    restore_map = {"[EMAIL_1]": "a@example.com", "[PHONE_1]": "07701234567"}
    reply = "Contact [EMAIL_1] or PHONE_1, also [ email_1 ]."
    expected = "Contact a@example.com or 07701234567, also a@example.com."
    for size in range(1, 12):
        buf, out = "", ""
        for i in range(0, len(reply), size):
            buf += reply[i:i + size]
            ready, buf = g.split_safe(buf)
            out += g.restore_text(ready, restore_map)
        out += g.restore_text(buf, restore_map)
        assert out == expected, size


def test_restore_store_pops_once_and_expires(monkeypatch):
    store = g.RestoreStore(ttl=10, max_entries=2)
    store.put("a", {"restore_map": {}, "notice": "n"})
    assert store.pop("a") == {"restore_map": {}, "notice": "n"}
    assert store.pop("a") is None
    clock = [1000.0]
    monkeypatch.setattr(g.time, "monotonic", lambda: clock[0])
    store.put("b", {"x": 1})
    clock[0] += 11
    assert store.pop("b") is None
    for ref in ("c", "d", "e"):
        store.put(ref, {})
    assert len(store) == 2 and store.pop("c") is None


def test_collect_and_write_segments_handle_text_parts_and_flag_images():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "hi a@example.com"}]},
        {"role": "assistant", "content": None, "tool_calls": []},
    ]
    segments, non_text = g.collect_segments(messages)
    assert not non_text and [s[3] for s in segments] == ["sys", "hi a@example.com"]
    g.write_segments(messages, segments, ["sys", "hi [EMAIL_1]"])
    assert messages[1]["content"][0]["text"] == "hi [EMAIL_1]"
    _, non_text = g.collect_segments([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])
    assert non_text


def test_guardrail_refuses_to_start_without_key(monkeypatch):
    monkeypatch.setenv("SCORPION_SERVICE_KEY", "")
    with pytest.raises(RuntimeError):
        g.ScorpionGuardrail(guardrail_name="scorpion")
