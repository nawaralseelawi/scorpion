# Scorpion research platform

A chat interface for the Scorpion study: every message an employee sends passes through the Scorpion
engine before it can reach a cloud model.

```
browser ──HTTPS──> Caddy ──> Open WebUI ──> LiteLLM proxy ──────────────> Anthropic API
                                              │  pre_call / post_call      (claude-sonnet-5-5,
                                              ▼                             claude-haiku-5-5)
                                     Scorpion service (engine 0.5.1,
                                     policy oil_generic_v1 rev 1.1)
```

```mermaid
sequenceDiagram
    participant U as Employee (Open WebUI)
    participant L as LiteLLM + Scorpion guardrail
    participant S as Scorpion service
    participant M as Claude (Anthropic)
    U->>L: chat request (whole history)
    L->>S: POST /v1/inspect (all text segments)
    S-->>L: action, level, redacted texts, restore map, notice
    alt block / block_alert / reroute without local model / non-text part / service down
        L-->>U: sting as a normal assistant reply (model never called)
    else allow / warn / redact
        L->>M: request (placeholders instead of values)
        M-->>L: reply (streamed)
        L-->>U: notice + reply with original values restored
    end
```

## Behaviour

| Engine decision | What the employee sees | What the model receives |
|---|---|---|
| `allow`, `allow_logged` | the reply | the request unchanged |
| `warn` | the notice, then the reply | the request unchanged |
| `redact` | the notice, then the reply with the original values put back | values replaced by `[EMAIL_1]`, `[PHONE_1]`, ... |
| `reroute_local` | the reply of the on-premises model, or, when none is configured (this deployment), the sting explaining why it was not sent | nothing (no cloud call) |
| `block`, `block_alert` | the sting | nothing |

* The whole conversation is inspected on every turn, not only the last message: chat front ends resend
  the history, and earlier replies contain original values already restored.
* Placeholders are numbered per request, so the same value keeps the same placeholder across messages.
* A request with a non-text part (image, audio) is refused, since the engine inspects text only.
  Documents uploaded in Open WebUI are converted to text and are inspected.
* If the inspection service is unreachable the request is refused (fail closed).
* The restore map never enters the request body: it stays in the LiteLLM process (bounded store,
  15-minute expiry) and is removed once the reply is restored.
* No prompt or reply text is logged. The service logs one JSON line per request with action, level,
  finding counts, rule ids and an HMAC fingerprint (`SCORPION_LOG_HMAC_KEY`). LiteLLM runs with
  `turn_off_message_logging`.
* Open WebUI background tasks (title, tags, follow-ups, query generation), web search, code execution,
  memories and community sharing are switched off; admins cannot read users' chats.

## Files

```
platform/
├── docker-compose.yml        four services; only Caddy publishes ports (80, 443)
├── Caddyfile                 HTTPS reverse proxy for Open WebUI
├── .env.example              list of the secrets (.env itself is never committed)
├── make_env.sh               creates .env with random secrets, asks for host name and Anthropic key
├── scorpion_service/         FastAPI inspection service around the engine
│   ├── app.py
│   ├── Dockerfile
│   └── requirements.txt
├── litellm/                  LiteLLM proxy 1.106.6 with the Scorpion guardrail
│   ├── scorpion_guardrail.py
│   ├── config.yaml
│   ├── Dockerfile
│   └── requirements.txt
└── tests/
    ├── test_units.py         service and guardrail helpers
    ├── test_e2e.py           real LiteLLM proxy + service + fake model, streaming and non-streaming
    └── echo_upstream.py      fake OpenAI-compatible model used by test_e2e.py
```

## Tests

```bash
python -m venv .venv && . .venv/bin/activate
pip install "litellm[proxy]==1.106.6" fastapi==0.162.0 uvicorn==0.54.0 httpx pyyaml numpy pytest
python -m pytest -q platform/tests
```

31 tests (30 Oct 2026): 19 unit, 12 end-to-end. The end-to-end tests start the LiteLLM proxy with the
production guardrail and check, among others, that the fake model never receives an original value,
that placeholders split across stream chunks are restored, and that no original value appears in the
service or proxy logs.

## Deployment (Ubuntu 24.04 server, Docker)

1. Install Docker Engine and the compose plugin (docs.docker.com/engine/install/ubuntu).
2. `git clone https://github.com/nawaralseelawi/scorpion.git && cd scorpion/platform`
3. `./make_env.sh` (host name: a domain pointing at the server, or `<ip-with-dashes>.sslip.io`).
4. `docker compose up -d --build`
5. Open `https://<host name>` and create the first account at once: it becomes the administrator.
   Later sign-ups stay pending until the administrator approves them.

Update: `git pull && docker compose up -d --build`. Logs: `docker compose logs -f scorpion`.
Back-up: the `scorpion_open-webui-data` volume holds accounts and chats.

## Limits of this version

* No on-premises model: every `reroute_local` decision becomes a refusal with an explanation.
* Images and other non-text inputs are refused, not inspected.
* Tool-call arguments inside assistant messages are not inspected (tools are off in this deployment).
* Responses API (`/v1/responses`) and other non-chat endpoints are refused by the guardrail.
