# LiteLLM proxy with the Scorpion guardrail. Build context: the repository root.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    PYTHONPATH=/app
WORKDIR /app

COPY platform/litellm/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# The guardrail restores placeholders with the engine's own Scorpion.restore_checked.
COPY scorpion /app/scorpion
COPY policies /app/policies
COPY platform/litellm/scorpion_guardrail.py /app/scorpion_guardrail.py
COPY platform/litellm/config.yaml /app/config.yaml

RUN useradd --create-home --uid 10001 litellm
USER litellm

EXPOSE 4000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:4000/health/liveliness', timeout=4)"
CMD ["litellm", "--config", "/app/config.yaml", "--host", "0.0.0.0", "--port", "4000"]
