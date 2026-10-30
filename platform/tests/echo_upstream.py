"""Fake OpenAI-compatible model for the end-to-end tests.

It answers every chat request with "ECHO: " followed by the text of the last user message, so a test can
check two things at once: what the model provider actually received (redacted text, never originals) and
what the employee gets back (placeholders restored). Streaming replies are cut into 3-character chunks so
that placeholders are split across chunks. Every received body is kept and served at GET /_received.
"""
from __future__ import annotations

import json
import sys
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()
RECEIVED: list[dict] = []


def _last_user_text(body: dict) -> str:
    for msg in reversed(body.get("messages", [])):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


@app.get("/_received")
def received() -> JSONResponse:
    return JSONResponse(RECEIVED)


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    RECEIVED.append(body)
    reply = "ECHO: " + _last_user_text(body)
    created = int(time.time())
    if body.get("stream"):
        def gen():
            first = {"id": "c1", "object": "chat.completion.chunk", "created": created, "model": "echo",
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
            yield f"data: {json.dumps(first)}\n\n"
            for i in range(0, len(reply), 3):
                chunk = {"id": "c1", "object": "chat.completion.chunk", "created": created, "model": "echo",
                         "choices": [{"index": 0, "delta": {"content": reply[i:i + 3]}, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            last = {"id": "c1", "object": "chat.completion.chunk", "created": created, "model": "echo",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(last)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return JSONResponse({
        "id": "c1", "object": "chat.completion", "created": created, "model": "echo",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
