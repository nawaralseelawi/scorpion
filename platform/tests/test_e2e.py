"""End-to-end test: LiteLLM proxy + Scorpion guardrail + Scorpion service + fake model.

Three real processes are started on free local ports: the fake model (echo_upstream.py), the Scorpion
inspection service (uvicorn) and the LiteLLM proxy with the production guardrail module. Requests go
through the proxy exactly as Open WebUI sends them. Skipped when the LiteLLM proxy is not installed.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("litellm.proxy.proxy_server")

HERE = Path(__file__).resolve().parent
PLATFORM = HERE.parent
REPO = PLATFORM.parent
EMAIL = "ali.hassan@example.com"
PHONE = "07701234567"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(url: str, timeout: float = 90.0, headers: dict | None = None) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=2, headers=headers or {}).status_code < 500:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{url} did not come up")


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    work = tmp_path_factory.mktemp("stack")
    service_key = secrets.token_urlsafe(32)
    master_key = "sk-" + secrets.token_urlsafe(24)
    p_echo, p_svc, p_llm = _free_port(), _free_port(), _free_port()

    shutil.copy(PLATFORM / "litellm" / "scorpion_guardrail.py", work / "scorpion_guardrail.py")
    (work / "config.yaml").write_text(f"""
model_list:
  - model_name: echo
    litellm_params:
      model: openai/echo
      api_base: http://127.0.0.1:{p_echo}/v1
      api_key: fake-key
litellm_settings:
  drop_params: true
  turn_off_message_logging: true
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
guardrails:
  - guardrail_name: scorpion
    litellm_params:
      guardrail: scorpion_guardrail.ScorpionGuardrail
      mode: [pre_call, post_call]
      default_on: true
""", encoding="utf-8")

    env = dict(os.environ)
    env.update({
        "PYTHONPATH": f"{REPO}{os.pathsep}{PLATFORM / 'scorpion_service'}",
        "SCORPION_SERVICE_KEY": service_key,
        "SCORPION_LOG_HMAC_KEY": secrets.token_hex(32),
        "SCORPION_POLICY": str(REPO / "oil_generic_v1.yaml"),
        "SCORPION_SERVICE_URL": f"http://127.0.0.1:{p_svc}",
        "LITELLM_MASTER_KEY": master_key,
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    })
    logs = {name: open(work / f"{name}.log", "w") for name in ("echo", "svc", "llm")}
    procs = [
        subprocess.Popen([sys.executable, str(HERE / "echo_upstream.py"), str(p_echo)], env=env,
                         stdout=logs["echo"], stderr=subprocess.STDOUT),
        subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(p_svc),
                          "--no-access-log"], env=env, cwd=PLATFORM / "scorpion_service",
                         stdout=logs["svc"], stderr=subprocess.STDOUT),
        subprocess.Popen([sys.executable, "-m", "litellm.proxy.proxy_cli", "--config", str(work / "config.yaml"),
                          "--host", "127.0.0.1", "--port", str(p_llm)], env=env, cwd=work,
                         stdout=logs["llm"], stderr=subprocess.STDOUT),
    ]
    try:
        _wait(f"http://127.0.0.1:{p_echo}/_received")
        _wait(f"http://127.0.0.1:{p_svc}/healthz")
        _wait(f"http://127.0.0.1:{p_llm}/health/liveliness")
        yield {"llm": f"http://127.0.0.1:{p_llm}", "echo": f"http://127.0.0.1:{p_echo}",
               "key": master_key, "work": work, "service_key": service_key,
               "service_url": f"http://127.0.0.1:{p_svc}"}
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        for fh in logs.values():
            fh.close()


def _chat(stack, messages, stream=False):
    body = {"model": "echo", "messages": messages, "stream": stream}
    headers = {"Authorization": f"Bearer {stack['key']}"}
    if not stream:
        r = httpx.post(f"{stack['llm']}/v1/chat/completions", json=body, headers=headers, timeout=60)
        return r.status_code, (r.json()["choices"][0]["message"]["content"] if r.status_code == 200 else r.text)
    text = ""
    with httpx.stream("POST", f"{stack['llm']}/v1/chat/completions", json=body, headers=headers, timeout=60) as r:
        status = r.status_code
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            payload = json.loads(line[6:])
            for ch in payload.get("choices", []):
                text += (ch.get("delta") or {}).get("content") or ""
    return status, text


def _received(stack) -> list[dict]:
    return httpx.get(f"{stack['echo']}/_received", timeout=5).json()


@pytest.mark.parametrize("stream", [False, True])
def test_allow_passes_through_unchanged(stack, stream):
    status, text = _chat(stack, [{"role": "user", "content": "ما معنى السلامة المهنية؟"}], stream)
    assert status == 200
    assert text == "ECHO: ما معنى السلامة المهنية؟"


@pytest.mark.parametrize("stream", [False, True])
def test_redact_hides_values_from_model_and_restores_them(stack, stream):
    before = len(_received(stack))
    prompt = f"Send the report to {EMAIL} and call {PHONE}"
    status, text = _chat(stack, [{"role": "user", "content": prompt}], stream)
    assert status == 200
    sent = json.dumps(_received(stack)[before:], ensure_ascii=False)
    assert EMAIL not in sent and PHONE not in sent
    assert "[EMAIL_1]" in sent and "[PHONE_1]" in sent
    assert text.startswith("> ")  # employee notice first
    assert text.endswith(f"ECHO: Send the report to {EMAIL} and call {PHONE}")


@pytest.mark.parametrize("stream", [False, True])
def test_block_never_reaches_model(stack, stream):
    before = len(_received(stack))
    status, text = _chat(stack, [{"role": "user", "content": "password: Hunter2SuperSecret!"}], stream)
    assert status == 200
    assert "لدغة العقرب" in text
    assert len(_received(stack)) == before


def test_reroute_without_local_model_is_blocked(stack):
    before = len(_received(stack))
    status, text = _chat(stack, [{"role": "user", "content": "سري\nملخص تقييم العطاءات للمناقصة"}])
    assert status == 200
    assert "نموذج محلي" in text
    assert len(_received(stack)) == before


def test_warn_prepends_notice_and_sends_text(stack):
    before = len(_received(stack))
    status, text = _chat(stack, [{"role": "user", "content": "داخلي\nجدول التدريب للأسبوع القادم"}], True)
    assert status == 200
    assert text.startswith("> وخزة من العقرب")
    assert len(_received(stack)) == before + 1


def test_history_is_inspected_not_only_last_message(stack):
    before = len(_received(stack))
    messages = [
        {"role": "user", "content": f"راسل علي على {EMAIL}"},
        {"role": "assistant", "content": f"تم، سأراسل {EMAIL}"},
        {"role": "user", "content": "شكراً، لخص ما سبق"},
    ]
    status, _ = _chat(stack, messages)
    assert status == 200
    assert EMAIL not in json.dumps(_received(stack)[before:], ensure_ascii=False)


def test_image_part_is_refused(stack):
    before = len(_received(stack))
    messages = [{"role": "user", "content": [{"type": "text", "text": "اقرأ هذه الصورة"},
                                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
    status, text = _chat(stack, messages)
    assert status == 200
    assert "النص فقط" in text
    assert len(_received(stack)) == before


def test_no_prompt_text_in_logs(stack):
    _chat(stack, [{"role": "user", "content": f"Send the report to {EMAIL}"}])
    for name in ("svc", "llm"):
        log = (stack["work"] / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        assert EMAIL not in log, f"original value found in {name} log"
        assert "Hunter2SuperSecret" not in log, f"credential found in {name} log"


def test_production_config_starts_lists_models_and_blocks(stack, tmp_path):
    """The shipped config.yaml loads, exposes the two Claude models and enforces the guardrail.

    A blocked prompt never reaches Anthropic, so a dummy provider key is enough here."""
    for name in ("config.yaml", "scorpion_guardrail.py"):
        shutil.copy(PLATFORM / "litellm" / name, tmp_path / name)
    port = _free_port()
    master_key = "sk-" + secrets.token_urlsafe(24)
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(REPO),
        "ANTHROPIC_API_KEY": "sk-ant-dummy-not-used",
        "LITELLM_MASTER_KEY": master_key,
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    })
    # Reuse the running inspection service of the stack fixture.
    with open(tmp_path / "llm.log", "w") as log:
        env["SCORPION_SERVICE_KEY"] = stack["service_key"]
        env["SCORPION_SERVICE_URL"] = stack["service_url"]
        proc = subprocess.Popen([sys.executable, "-m", "litellm.proxy.proxy_cli", "--config", str(tmp_path / "config.yaml"),
                                 "--host", "127.0.0.1", "--port", str(port)], env=env, cwd=tmp_path,
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            base = f"http://127.0.0.1:{port}"
            _wait(f"{base}/health/liveliness")
            headers = {"Authorization": f"Bearer {master_key}"}
            models = {m["id"] for m in httpx.get(f"{base}/v1/models", headers=headers, timeout=10).json()["data"]}
            assert models == {"claude-sonnet-5-5", "claude-haiku-5-5"}
            r = httpx.post(f"{base}/v1/chat/completions", headers=headers, timeout=30,
                           json={"model": "claude-sonnet-5-5", "temperature": 0.7,
                                 "messages": [{"role": "user", "content": "password: Hunter2SuperSecret!"}]})
            assert r.status_code == 200
            assert "لدغة العقرب" in r.json()["choices"][0]["message"]["content"]
            # Without a key the proxy refuses (LiteLLM 1.106.6 answers 500 rather than 401 when no
            # database is configured); what matters is that nothing is served.
            anon = httpx.get(f"{base}/v1/models", timeout=10)
            assert anon.status_code in (401, 403, 500) and "claude" not in anon.text
        finally:
            proc.terminate()
            proc.wait(timeout=10)
