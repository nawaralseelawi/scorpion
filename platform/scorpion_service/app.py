"""Scorpion inspection service (FastAPI).

The LiteLLM gateway calls this service once per chat request, before the request leaves for a
model. The service runs the Scorpion engine on every text message of the conversation and returns
one decision for the whole request:

  allow / allow_logged   messages unchanged
  warn                   messages unchanged, plus a notice for the employee
  redact                 messages with values replaced by placeholders, plus the restore map
  reroute_local          the request goes to the on-premises model named in SCORPION_LOCAL_MODEL;
                         when no local model is configured it is blocked instead (Genome, 13 Oct 2026:
                         blocking is reserved for credentials, top secret and the absence of a local model)
  block / block_alert    the request is refused with the bilingual sting

Every message of the conversation is inspected, not only the last one: chat front ends resend the
whole history on each turn, and that history contains the model's earlier replies with original
values already restored.

Security
  - Callers authenticate with the X-Scorpion-Key header (constant-time comparison).
  - Prompt text and original values are never logged; the log line carries action, level, types,
    counts, rule ids and an HMAC fingerprint (SCORPION_LOG_HMAC_KEY), as produced by the engine.
  - The restore map is returned only to the gateway on the internal Docker network and is not stored.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from scorpion import Scorpion
from scorpion.policy import ACTION_SEVERITY, BLOCKING, load_policy

SERVICE_VERSION = "0.1.0"
MAX_TOTAL_CHARS = 200_000
DESTINATIONS = {"cloud", "local", "external_tool"}

NO_LOCAL_MODEL_MESSAGE = {
    "ar": ("لدغة العقرب: رسالتك مصنفة ({level}) ويجب أن تُعالج داخل المؤسسة، ولا يتوفر نموذج محلي في هذه النسخة، "
           "لذلك لم تُرسل. احذف التفاصيل المصنفة أو استبدلها بوصف عام ثم أعد المحاولة."),
    "en": ("Scorpion sting: your message is classified ({level}) and must be processed inside the organization; "
           "this instance has no on-premises model, so it was not sent. Remove the classified details or "
           "replace them with a general description and try again."),
}

logger = logging.getLogger("scorpion.service")
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

_PLACEHOLDER = re.compile(r"\[([A-Z][A-Z0-9_]*?)_(\d+)\]")


class Message(BaseModel):
    role: str
    content: str


class InspectRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    destination: str = "cloud"
    user_role: Optional[str] = None
    lang: Optional[str] = None


class InspectResponse(BaseModel):
    action: str
    level: str
    message: Optional[str]
    notice: Optional[str]
    messages: list[str]
    restore_map: dict[str, str]
    reroute_model: Optional[str]


class Settings:
    """Read once at start-up; a missing service key is a configuration error, not a default."""

    def __init__(self) -> None:
        key = os.environ.get("SCORPION_SERVICE_KEY", "")
        if len(key) < 32:
            raise RuntimeError("SCORPION_SERVICE_KEY must be set to a random value of at least 32 characters")
        self.service_key = key.encode("utf-8")
        self.policy_path = Path(os.environ.get("SCORPION_POLICY", "/app/oil_generic_v1.yaml"))
        self.local_model = os.environ.get("SCORPION_LOCAL_MODEL", "").strip() or None
        self.lang = os.environ.get("SCORPION_LANG", "ar")


def _renumber(text: str, restore_map: dict[str, str], value_to_ph: dict[str, str],
              counters: dict[str, int], merged: dict[str, str]) -> str:
    """Give the placeholders of one message request-wide numbers.

    The engine numbers placeholders per message ([EMAIL_1] in two messages may hide two different
    addresses). Within one request every distinct original value gets one placeholder, and the same
    value seen in two messages keeps the same placeholder, so the model sees a consistent text."""
    local: dict[str, str] = {}
    for ph, original in restore_map.items():
        if original in value_to_ph:
            local[ph] = value_to_ph[original]
            continue
        m = _PLACEHOLDER.fullmatch(ph)
        kind = m.group(1) if m else "VALUE"
        counters[kind] = counters.get(kind, 0) + 1
        new = f"[{kind}_{counters[kind]}]"
        value_to_ph[original] = new
        merged[new] = original
        local[ph] = new
    return _PLACEHOLDER.sub(lambda m: local.get(m.group(0), m.group(0)), text)


def create_app(settings: Settings | None = None, engine: Scorpion | None = None) -> FastAPI:
    settings = settings or Settings()
    engine = engine or Scorpion(policy=load_policy(settings.policy_path))
    app = FastAPI(title="Scorpion inspection service", version=SERVICE_VERSION, docs_url=None, redoc_url=None)

    def _authorize(key: Optional[str]) -> None:
        if not key or not hmac.compare_digest(key.encode("utf-8"), settings.service_key):
            raise HTTPException(status_code=401, detail="invalid service key")

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "service": SERVICE_VERSION, "policy": engine.policy.raw.get("policy_id", settings.policy_path.name),
                "local_model": settings.local_model is not None}

    @app.post("/v1/inspect", response_model=InspectResponse)
    def inspect(req: InspectRequest, x_scorpion_key: Optional[str] = Header(default=None)) -> InspectResponse:
        _authorize(x_scorpion_key)
        if req.destination not in DESTINATIONS:
            raise HTTPException(status_code=422, detail=f"destination must be one of {sorted(DESTINATIONS)}")
        if sum(len(m.content) for m in req.messages) > MAX_TOTAL_CHARS:
            raise HTTPException(status_code=413, detail="conversation too long for inspection")
        lang = req.lang or settings.lang

        decisions = [engine.inspect(m.content, destination=req.destination, user_role=req.user_role, lang=lang)
                     for m in req.messages]
        strongest = max(decisions, key=lambda d: (ACTION_SEVERITY.index(d.action), engine.policy.level_index(d.level)))
        action, level, message = strongest.action, strongest.level, strongest.message
        top_level = max((d.level for d in decisions), key=engine.policy.level_index)
        reroute_model = None
        notice = None
        out_messages = [m.content for m in req.messages]
        merged: dict[str, str] = {}

        if action == "reroute_local":
            if settings.local_model:
                reroute_model = settings.local_model
            else:
                level_label = engine.policy.level_labels.get(level, {}).get(lang, level)
                message = NO_LOCAL_MODEL_MESSAGE.get(lang, NO_LOCAL_MODEL_MESSAGE["en"]).format(level=level_label)
                action = "block"
        elif action == "redact":
            value_to_ph: dict[str, str] = {}
            counters: dict[str, int] = {}
            out_messages = [
                _renumber(d.redacted_text, d.restore_map, value_to_ph, counters, merged) if d.redacted_text is not None else m.content
                for m, d in zip(req.messages, decisions)
            ]
            notice = message
        elif action == "warn":
            notice = message

        if action in BLOCKING:
            out_messages, merged, notice = [], {}, None

        logger.info(json.dumps({
            "event": "scorpion.decision", "action": action, "level": top_level, "destination": req.destination,
            "messages": len(req.messages), "reroute_model": reroute_model,
            "per_message": [d.to_log() for d in decisions],
        }, ensure_ascii=False))
        return InspectResponse(action=action, level=top_level, message=message if action in BLOCKING else None,
                               notice=notice, messages=out_messages, restore_map=merged, reroute_model=reroute_model)

    return app


app = create_app() if os.environ.get("SCORPION_SERVICE_KEY") else None
