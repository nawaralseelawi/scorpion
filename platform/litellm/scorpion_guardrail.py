"""Scorpion guardrail for the LiteLLM proxy.

Registered in config.yaml as `scorpion_guardrail.ScorpionGuardrail` with mode [pre_call, post_call] and
default_on: true, so every chat request that reaches the proxy passes through it.

Request path (pre_call)
  1. Every text segment of every message (system, user, assistant, tool; plain strings and text parts)
     is sent to the Scorpion inspection service in one call. The whole history is inspected because
     chat front ends resend it on every turn, and earlier replies carry original values already restored.
  2. block / block_alert: the model is never called; the sting is returned as a normal assistant reply
     (HTTP 200, stream-aware) through ModifyResponseException.
  3. reroute_local: the request model is switched to the on-premises model named by the service.
  4. redact: message texts are replaced by the redacted texts; the restore map stays in this process.
  5. warn / redact: the employee notice is kept for the reply.
  Non-text parts (images, audio, files) cannot be inspected, so a request that carries one is refused.
  If the service cannot be reached or answers with an error, the request is refused (fail closed).

Reply path (post_call)
  Placeholders in the model reply are replaced by the original values (Scorpion.restore_checked) and the
  notice is put in front of the reply. Streaming replies are buffered only as far as needed so that a
  placeholder split across two chunks is still restored.

Security
  - The restore map is never written into the request body, so it cannot reach the model provider or
    the LiteLLM logs; it lives in an in-process store keyed by a random reference and expires.
  - Nothing from the prompt or the reply is logged; log lines carry action, level and counts only.
  - The service key is read from SCORPION_SERVICE_KEY and is never logged.
"""
from __future__ import annotations

import logging
import os
import re
import secrets
import time
from collections import OrderedDict
from typing import Any, AsyncGenerator, Optional

import httpx
from fastapi import HTTPException
from litellm.exceptions import ModifyResponseException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.guardrails import GuardrailEventHooks

from scorpion import Scorpion

logger = logging.getLogger("scorpion.guardrail")

BLOCKING = {"block", "block_alert"}
CHAT_CALL_TYPES = {"completion", "acompletion"}
REF_KEY = "scorpion_ref"
HOLD_LIMIT = 64  # longest tail kept back while streaming (a placeholder is far shorter)

TEXT_ONLY_MESSAGE = {
    "ar": ("لدغة العقرب: هذه النسخة تفحص النص فقط ولا تستطيع فحص الصور أو المرفقات غير النصية، "
           "لذلك لم تُرسل رسالتك. أرسل المحتوى نصاً ثم أعد المحاولة."),
    "en": ("Scorpion sting: this instance inspects text only and cannot inspect images or other non-text "
           "attachments, so your message was not sent. Send the content as text and try again."),
}
UNAVAILABLE_MESSAGE = {
    "ar": "لدغة العقرب: خدمة الفحص غير متاحة الآن، لذلك لم تُرسل رسالتك. أعد المحاولة بعد قليل.",
    "en": "Scorpion sting: the inspection service is unavailable, so your message was not sent. Try again shortly.",
}

_OPEN_BRACKET_TAIL = re.compile(r"\[[^\[\]]*$")
_WORD_TAIL = re.compile(r"[A-Za-z0-9_]+$")


class RestoreStore:
    """Short-lived, bounded, in-process store for restore maps and notices.

    Entries are removed when the reply has been restored, and expire after `ttl` seconds when a reply
    never arrives (client disconnect, provider error)."""

    def __init__(self, ttl: float = 900.0, max_entries: int = 5000) -> None:
        self.ttl = ttl
        self.max_entries = max_entries
        self._items: "OrderedDict[str, tuple[float, dict[str, Any]]]" = OrderedDict()

    def _purge(self) -> None:
        now = time.monotonic()
        while self._items:
            ref, (stamp, _) = next(iter(self._items.items()))
            if now - stamp <= self.ttl:
                break
            self._items.pop(ref, None)

    def put(self, ref: str, value: dict[str, Any]) -> None:
        self._purge()
        self._items[ref] = (time.monotonic(), value)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def pop(self, ref: Optional[str]) -> Optional[dict[str, Any]]:
        self._purge()
        if not ref:
            return None
        item = self._items.pop(ref, None)
        return item[1] if item else None

    def __len__(self) -> int:
        return len(self._items)


def split_safe(buffer: str) -> tuple[str, str]:
    """Split streamed text into (ready, held).

    `held` is the shortest tail that could still be the beginning of a placeholder: an opening bracket
    not yet closed ("[EMA", "[ EMAIL_1 ") or a trailing identifier that may continue ("EMAIL_", "EMAIL_1").
    A tail longer than HOLD_LIMIT cannot be a placeholder and is released."""
    cut = len(buffer)
    m = _OPEN_BRACKET_TAIL.search(buffer)
    if m and len(buffer) - m.start() <= HOLD_LIMIT:
        cut = m.start()
    w = _WORD_TAIL.search(buffer)
    if w and len(buffer) - w.start() <= HOLD_LIMIT:
        cut = min(cut, w.start())
    return buffer[:cut], buffer[cut:]


def restore_text(text: str, restore_map: dict[str, str]) -> str:
    if not text or not restore_map:
        return text
    return Scorpion.restore_checked(text, restore_map).text


def format_notice(notice: Optional[str]) -> str:
    return f"> {notice}\n\n" if notice else ""


def collect_segments(messages: list[dict[str, Any]]) -> tuple[list[tuple[int, Optional[int], str, str]], bool]:
    """Return the text segments of a chat request and whether it carries any non-text part.

    A segment is (message index, part index or None, role, text)."""
    segments: list[tuple[int, Optional[int], str, str]] = []
    non_text = False
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user"))
        content = msg.get("content")
        if isinstance(content, str):
            segments.append((i, None, role, content))
        elif isinstance(content, list):
            for j, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    segments.append((i, j, role, part["text"]))
                elif isinstance(part, str):
                    segments.append((i, j, role, part))
                else:
                    non_text = True
    return segments, non_text


def write_segments(messages: list[dict[str, Any]], segments: list[tuple[int, Optional[int], str, str]],
                   texts: list[str]) -> None:
    for (i, j, _, _), text in zip(segments, texts):
        if j is None:
            messages[i]["content"] = text
        elif isinstance(messages[i]["content"][j], dict):
            messages[i]["content"][j]["text"] = text
        else:
            messages[i]["content"][j] = text


class ScorpionGuardrail(CustomGuardrail):
    """LiteLLM custom guardrail that routes every chat request through the Scorpion service."""

    def __init__(self, **kwargs: Any) -> None:
        key = os.environ.get("SCORPION_SERVICE_KEY", "")
        if len(key) < 32:
            raise RuntimeError("SCORPION_SERVICE_KEY must be set to a random value of at least 32 characters")
        self._service_key = key
        self.service_url = os.environ.get("SCORPION_SERVICE_URL", "http://scorpion:8100").rstrip("/")
        self.destination = os.environ.get("SCORPION_DESTINATION", "cloud")
        self.lang = os.environ.get("SCORPION_LANG", "ar")
        self.timeout = float(os.environ.get("SCORPION_TIMEOUT_SECONDS", "15"))
        self.store = RestoreStore()
        self._client: Optional[httpx.AsyncClient] = None
        kwargs.setdefault("default_on", True)
        super().__init__(**kwargs)

    # Scorpion is not optional per request: callers cannot opt out through request metadata.
    def should_run_guardrail(self, data: Any, event_type: GuardrailEventHooks) -> bool:
        if event_type in (GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call):
            return True
        return super().should_run_guardrail(data=data, event_type=event_type)

    def _message(self, table: dict[str, str]) -> str:
        return table.get(self.lang, table["en"])

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    def _refuse(self, message: str, data: dict, info: dict[str, Any]) -> ModifyResponseException:
        return ModifyResponseException(message=message, model=str(data.get("model", "")), request_data=data,
                                       guardrail_name=self.guardrail_name, detection_info=info)

    async def _inspect(self, segments: list[tuple[int, Optional[int], str, str]]) -> Optional[dict[str, Any]]:
        payload = {"messages": [{"role": role, "content": text} for _, _, role, text in segments],
                   "destination": self.destination, "lang": self.lang}
        try:
            resp = await self._http().post(f"{self.service_url}/v1/inspect", json=payload,
                                           headers={"X-Scorpion-Key": self._service_key})
        except httpx.HTTPError as exc:
            logger.error("scorpion service unreachable: %s", type(exc).__name__)
            return None
        if resp.status_code != 200:
            logger.error("scorpion service answered HTTP %s", resp.status_code)
            return None
        try:
            return resp.json()
        except ValueError:
            logger.error("scorpion service returned a non-JSON body")
            return None

    async def async_pre_call_hook(self, user_api_key_dict: Any, cache: Any, data: dict, call_type: str) -> Any:
        if call_type not in CHAT_CALL_TYPES:
            raise HTTPException(status_code=403, detail="Only chat completions pass through the Scorpion gateway.")
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            return data
        segments, non_text = collect_segments(messages)
        if non_text:
            raise self._refuse(self._message(TEXT_ONLY_MESSAGE), data, {"action": "block", "reason": "non_text_part"})
        if not segments:
            return data

        decision = await self._inspect(segments)
        if decision is None:
            raise self._refuse(self._message(UNAVAILABLE_MESSAGE), data, {"action": "block", "reason": "service_unavailable"})

        action = decision.get("action", "block")
        level = decision.get("level", "")
        logger.info("scorpion decision action=%s level=%s segments=%d", action, level, len(segments))

        if action in BLOCKING:
            raise self._refuse(decision.get("message") or self._message(UNAVAILABLE_MESSAGE), data,
                               {"action": action, "level": level})

        if decision.get("reroute_model"):
            data["model"] = decision["reroute_model"]

        out_texts = decision.get("messages") or []
        if action == "redact":
            if len(out_texts) != len(segments):
                raise self._refuse(self._message(UNAVAILABLE_MESSAGE), data, {"action": "block", "reason": "bad_service_reply"})
            write_segments(messages, segments, out_texts)

        restore_map = decision.get("restore_map") or {}
        notice = decision.get("notice")
        if restore_map or notice:
            ref = secrets.token_hex(16)
            self.store.put(ref, {"restore_map": restore_map, "notice": notice})
            metadata = data.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
                data["metadata"] = metadata
            metadata[REF_KEY] = ref
        return data

    @staticmethod
    def _ref(data: Any) -> Optional[str]:
        if not isinstance(data, dict):
            return None
        for key in ("metadata", "litellm_metadata"):
            md = data.get(key)
            if isinstance(md, dict) and isinstance(md.get(REF_KEY), str):
                return md[REF_KEY]
        return None

    async def async_post_call_success_hook(self, data: dict, user_api_key_dict: Any, response: Any) -> Any:
        if isinstance(data, dict) and data.get("stream") is True:
            return response  # streaming replies are restored chunk by chunk in the iterator hook
        entry = self.store.pop(self._ref(data))
        if entry is None:
            return response
        restore_map, notice = entry["restore_map"], entry["notice"]
        prefix_used = False
        for choice in getattr(response, "choices", None) or []:
            message = getattr(choice, "message", None)
            if message is None or not isinstance(getattr(message, "content", None), str):
                continue
            text = restore_text(message.content, restore_map)
            if not prefix_used:
                text = format_notice(notice) + text
                prefix_used = True
            message.content = text
        return response

    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict: Any, response: Any,
                                                      request_data: dict) -> AsyncGenerator[Any, None]:
        entry = self.store.pop(self._ref(request_data))
        if entry is None:
            async for chunk in response:
                yield chunk
            return
        restore_map: dict[str, str] = entry["restore_map"]
        pending_notice = format_notice(entry["notice"])
        buffer = ""
        last_chunk = None
        async for chunk in response:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                yield chunk
                continue
            last_chunk = chunk
            choice = choices[0]
            delta = getattr(choice, "delta", None)
            content = getattr(delta, "content", None) if delta is not None else None
            finished = getattr(choice, "finish_reason", None) is not None
            if isinstance(content, str):
                buffer += content
            if finished:
                ready, buffer = buffer, ""
            else:
                ready, buffer = split_safe(buffer)
            text_out = restore_text(ready, restore_map)
            if pending_notice and (text_out or finished or isinstance(content, str)):
                text_out = pending_notice + text_out
                pending_notice = ""
            if delta is not None and (isinstance(content, str) or text_out):
                delta.content = text_out
            yield chunk
        if (buffer or pending_notice) and last_chunk is not None:
            tail = last_chunk.model_copy(deep=True)
            tail.choices[0].delta.content = pending_notice + restore_text(buffer, restore_map)
            tail.choices[0].finish_reason = None
            yield tail
