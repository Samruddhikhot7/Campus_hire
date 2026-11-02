# ml-service image. Build context: repository root.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_RETRIES=10 \
    PIP_DEFAULT_TIMEOUT=120

# Tesseract for OCR of scanned PDFs (used through PyMuPDF).
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /srv
COPY pyproject.toml ./
# CPU-only torch first, so the requirements below do not pull the CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch~=2.15.0"
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['optional-dependencies']['ml-service']))" > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt

# bert-base-uncased, frozen, baked in at a pinned revision: no network call at request time.
# (HF_HUB_DISABLE_XET: the xet download path fails for this repository.)
ARG BERT_REPO=google-bert/bert-base-uncased
ARG BERT_REVISION=86b5e0934494bd15c9632b12f734a8a67f723594
RUN HF_HUB_DISABLE_XET=1 HF_HOME=/tmp/hf python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt'])" \
      "$BERT_REPO" "$BERT_REVISION" /srv/models/hf/bert-base-uncased \
 && echo "$BERT_REVISION" > /srv/models/hf/bert-base-uncased/REVISION \
 && rm -rf /tmp/hf /srv/models/hf/bert-base-uncased/.cache \
 && mkdir -p /srv/models/similarity /srv/cache/embeddings \
 && chown app:app /srv/cache/embeddings
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/hf \
    SIMILARITY_EMBEDDING_MODEL=/srv/models/hf/bert-base-uncased \
    SIMILARITY_EMBEDDING_CACHE=/srv/cache/embeddings

COPY ml ./ml
ENV PYTHONPATH=/srv

USER app:app
EXPOSE 8001
CMD ["uvicorn", "ml.service:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
