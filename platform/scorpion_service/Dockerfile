# Build context: the repository root (docker-compose sets it), so the engine package and the
# reference policy are copied from the same commit that is being deployed.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY platform/scorpion_service/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY scorpion /app/scorpion
COPY policies /app/policies
COPY oil_generic_v1.yaml /app/oil_generic_v1.yaml
COPY platform/scorpion_service/app.py /app/app.py

RUN useradd --create-home --uid 10001 scorpion
USER scorpion

EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/healthz', timeout=4)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8100", "--workers", "2", "--no-access-log"]
