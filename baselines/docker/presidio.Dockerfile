# Presidio Analyzer baseline, current release, default English pipeline. Build context: repository root.
#   docker build -f baselines/docker/presidio.Dockerfile -t scorpion-presidio .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /work

RUN pip install --no-cache-dir presidio-analyzer==2.2.366 pyyaml \
 && pip install --no-cache-dir https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl \
 && python -c "from presidio_analyzer import AnalyzerEngine; AnalyzerEngine().analyze(text='test', language='en')" \
 && pip freeze > /opt/presidio-freeze.txt

CMD ["python", "baselines/run_presidio.py", "--help"]
