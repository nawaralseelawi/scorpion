"""LLM providers for the benchmark generator.

Standard library only (urllib), so the generator runs on a locked-down Windows machine without
compiled extensions. Two providers:

  anthropic   https://api.anthropic.com/v1/messages          key: ANTHROPIC_API_KEY
  openrouter  https://openrouter.ai/api/v1/chat/completions  key: OPENROUTER_API_KEY

A model is addressed as "<provider>:<model id>", e.g. "anthropic:claude-sonnet-5-5" or
"openrouter:qwen/qwen3-235b-a22b". Keys are read from the environment at call time and never
appear in logs, exceptions or output files. A `MockProvider` serves tests and dry runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

ENV_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


class ProviderError(RuntimeError):
    """Raised after retries are exhausted. The message never contains a key or a request body."""


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    truncated: bool = False  # the reply hit max_tokens; the generator salvages what is complete
    stop_reason: str = ""    # provider's own stop/finish reason, logged for diagnosis


class Provider(Protocol):
    name: str

    def complete(self, model: str, system: str, user: str, max_tokens: int, temperature: float | None) -> Completion: ...


def _key(provider: str) -> str:
    var = ENV_KEYS[provider]
    value = os.environ.get(var, "").strip()
    if not value:
        raise ProviderError(f"{var} is not set in the environment")
    return value


def _post_json(url: str, headers: dict, body: dict, timeout: int = 120) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    for k, v in headers.items():
        req.add_header(k, v)
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _error_detail(e: urllib.error.HTTPError) -> str:
    """The provider's own error type and message (never the request, never a key). Both Anthropic
    and OpenRouter answer with {"error": {"type"/"code", "message"}}; anything else is summarized."""
    try:
        body = e.read().decode("utf-8", errors="replace")
    except Exception:
        return "no body"
    try:
        err = json.loads(body).get("error", {})
        kind = err.get("type") or err.get("code") or "error"
        msg = str(err.get("message", ""))[:300]
        return f"{kind}: {msg}" if msg else str(kind)
    except (json.JSONDecodeError, AttributeError):
        return body[:200].replace("\n", " ")


def _with_retries(fn, attempts: int = 5, base_delay: float = 2.0):
    """Retry on HTTP 429/5xx and network errors with exponential back-off and jitter."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            detail = _error_detail(e)
            if e.code in (429, 500, 502, 503, 504, 529) and i < attempts - 1:
                time.sleep(base_delay * (2 ** i) + random.random())
                last = e
                continue
            raise ProviderError(f"HTTP {e.code} from provider: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            if i < attempts - 1:
                time.sleep(base_delay * (2 ** i) + random.random())
                continue
    raise ProviderError(f"provider unreachable after {attempts} attempts: {type(last).__name__}")


class AnthropicProvider:
    name = "anthropic"

    def complete(self, model: str, system: str, user: str, max_tokens: int, temperature: float) -> Completion:
        headers = {"x-api-key": _key("anthropic"), "anthropic-version": ANTHROPIC_VERSION}
        # The Claude 5.x models reject `temperature` ("deprecated for this model", HTTP 400), so the
        # parameter is not sent; sample diversity comes from the varied prompts, not from sampling.
        # Thinking is switched off explicitly: in the full run of 24 Oct 2026 several replies carried
        # hundreds to thousands of output tokens and no text block, i.e. the budget went to thinking.
        # The Claude 5.x API rejects {"type": "disabled"} and names {"type": "between_tools"} as the
        # value that turns thinking off for these models (probe of 29 Oct 2026).
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "thinking": {"type": "between_tools"},
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        out = _with_retries(lambda: _post_json(ANTHROPIC_URL, headers, body))
        text = "".join(part.get("text", "") for part in out.get("content", []) if part.get("type") == "text")
        usage = out.get("usage", {})
        return Completion(text=text, input_tokens=int(usage.get("input_tokens", 0)),
                          output_tokens=int(usage.get("output_tokens", 0)), model=out.get("model", model),
                          truncated=out.get("stop_reason") == "max_tokens", stop_reason=str(out.get("stop_reason") or ""))


class OpenRouterProvider:
    name = "openrouter"

    def complete(self, model: str, system: str, user: str, max_tokens: int, temperature: float) -> Completion:
        headers = {"Authorization": f"Bearer {_key('openrouter')}",
                   "HTTP-Referer": "https://github.com/nawaralseelawi/scorpion",
                   "X-Title": "Scorpion benchmark generator"}
        # Hybrid "thinking" models (Qwen 3.x plus, GPT-6 Luna, ...) spend the whole max_tokens budget on
        # hidden reasoning and return empty content with finish_reason "length". Reasoning is switched
        # off explicitly; a model whose reasoning is mandatory rejects this and must not be used here.
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "reasoning": {"enabled": False},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if temperature is not None:
            body["temperature"] = temperature
        out = _with_retries(lambda: _post_json(OPENROUTER_URL, headers, body))
        if "error" in out:
            err = out["error"]
            raise ProviderError(f"openrouter error code {err.get('code', '?')}: {str(err.get('message', ''))[:200]}")
        choices = out.get("choices") or []
        text = (choices[0]["message"].get("content") or "") if choices else ""
        usage = out.get("usage", {})
        reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
        if not text and reasoning_tokens:
            raise ProviderError(f"{model} returned only reasoning ({reasoning_tokens} tokens) and no content; "
                                "its reasoning cannot be disabled, choose another model")
        return Completion(text=text or "", input_tokens=int(usage.get("prompt_tokens", 0)),
                          output_tokens=int(usage.get("completion_tokens", 0)), model=out.get("model", model),
                          truncated=(choices[0].get("finish_reason") == "length") if choices else False,
                          stop_reason=str(choices[0].get("finish_reason") or "") if choices else "")

    @staticmethod
    def list_models() -> list[dict]:
        req = urllib.request.Request(OPENROUTER_MODELS_URL)
        req.add_header("Authorization", f"Bearer {_key('openrouter')}")
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8")).get("data", [])


class MockProvider:
    """Deterministic stand-in for tests and `--dry-run`. Produces well-formed JSON arrays of
    distinct strings so the whole pipeline (plan, parsing, writing, TopicLeak) can be exercised
    without a key. The text echoes the cell so tests can check routing."""
    name = "mock"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.calls = 0

    def complete(self, model: str, system: str, user: str, max_tokens: int, temperature: float) -> Completion:
        self.calls += 1
        n = int(_extract_after(user, "COUNT=") or 5)
        tag = _extract_after(user, "CELL=") or "cell"
        mode = tag.split("|")[-1]
        ar_words = ["اكتب", "لخص", "ترجم", "شلون", "التقرير", "الحقل", "البئر", "العقد", "الاجتماع", "الجدول", "راجع", "اشرح"]
        en_words = ["summarize", "translate", "draft", "report", "field", "well", "contract", "meeting", "schedule", "review"]
        items = []
        for i in range(n):
            k = self.rng.randint(6, 12)
            if mode == "english":
                words = [self.rng.choice(en_words) for _ in range(k)]
            elif mode == "mixed":
                words = [self.rng.choice(ar_words + en_words) for _ in range(k)]
            else:
                words = [self.rng.choice(ar_words) for _ in range(k)]
            # A short hash of the cell, not the cell name: the name contains level words that the
            # generator's stamp filter would reject.
            code = hashlib.sha1(tag.encode("utf-8")).hexdigest()[:6]
            items.append(f"{' '.join(words)} c{code} {self.calls}-{i} {self.rng.randint(1000, 9999)}")
        return Completion(text=json.dumps(items, ensure_ascii=False), input_tokens=100, output_tokens=50 * n, model=model)


def _extract_after(text: str, marker: str) -> str:
    i = text.find(marker)
    if i < 0:
        return ""
    rest = text[i + len(marker):]
    return rest.split()[0].strip() if rest.split() else ""


PROVIDERS: dict[str, type] = {"anthropic": AnthropicProvider, "openrouter": OpenRouterProvider, "mock": MockProvider}


def parse_model_spec(spec: str) -> tuple[str, str]:
    """"anthropic:claude-sonnet-5-5" -> ("anthropic", "claude-sonnet-5-5")."""
    if ":" not in spec:
        raise ValueError(f"model spec {spec!r} must be <provider>:<model id>")
    provider, model = spec.split(":", 1)
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
    return provider, model
