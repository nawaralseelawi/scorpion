# LLM Guard 0.3.10 baseline, pinned. Build context: repository root.
#   docker build -f baselines/docker/llmguard.Dockerfile -t scorpion-llmguard .
# llm-guard 0.3.10 (14 Mar 2024) pins torch==2.0.1 and transformers==4.38.2, so the image uses Python 3.11
# and only package versions uploaded before 15 Mar 2024 (pip --uploaded-prior-to): newer releases of its
# transitive dependencies break it (pyarrow >= 2025 needs NumPy 2, which torch 2.0.1 cannot use).
# scikit-learn is listed explicitly: span-marker 1.5.0 imports it without declaring it.
# The DeBERTa model is downloaded at build time, so runs need no network.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /work

RUN pip install --no-cache-dir pip==26.3 \
 && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.0.1 \
 && pip install --no-cache-dir --prefer-binary --uploaded-prior-to 2024-03-15T00:00:00Z "numpy<2" spacy==3.7.4 presidio-analyzer==2.2.353 presidio-anonymizer==2.2.353 \
        llm-guard==0.3.10 scikit-learn pyyaml \
 && pip install --no-cache-dir https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl \
 && python -c "from llm_guard.input_scanners import Anonymize, Secrets; from llm_guard.vault import Vault; Anonymize(Vault()); Secrets()" \
 && pip freeze > /opt/llmguard-freeze.txt

CMD ["python", "baselines/run_llmguard.py", "--help"]
