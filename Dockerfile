# Stage 1: Build React + Vite Control Room SPA
FROM node:22-alpine AS frontend-builder

WORKDIR /build
COPY Kiaro/frontend/package.json Kiaro/frontend/package-lock.json ./
RUN npm ci

COPY Kiaro/frontend/index.html Kiaro/frontend/tsconfig.json Kiaro/frontend/tsconfig.app.json Kiaro/frontend/vite.config.ts ./
COPY Kiaro/frontend/public ./public
COPY Kiaro/frontend/src ./src
RUN npm run build

# Stage 2: Build Python virtualenv (production deps only)
FROM python:3.11-slim AS backend-builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY Kiaro/backend/requirements.txt .
RUN grep -vE '^(pytest|ruff|httpx)' requirements.txt > requirements-prod.txt && \
    pip install --upgrade pip && \
    pip install -r requirements-prod.txt

# Stage 3: Single-container runtime (Render Free 512 MB & generic Docker compatible)
FROM python:3.11-slim AS runtime

ARG MODEL_CACHE_URL="https://github.com/adarshshukla4312/kairo/releases/download/v1.1.0/kairo-model-cache-v1.1.0.tar.gz"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    STATIC_DIR="/app/static" \
    PORT=10000 \
    KAIRO_ENV=production \
    KAIRO_LOG_FORMAT=json \
    KAIRO_LOG_LEVEL=INFO \
    KAIRO_LOG_TO_FILE=false \
    KAIRO_LOW_MEM_ORT=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ORT_INTRA_OP_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    KAIRO_MODEL_CACHE_URL="${MODEL_CACHE_URL}"

RUN groupadd --gid 1000 kairo && \
    useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash kairo

WORKDIR /app

COPY --from=backend-builder --chown=1000:1000 /opt/venv /opt/venv
COPY --from=frontend-builder --chown=1000:1000 /build/dist /app/static
COPY Kiaro/backend /tmp/kairo_backend

RUN cp -r /tmp/kairo_backend/app /app/app && \
    cp -r /tmp/kairo_backend/data /app/data && \
    cp -r /tmp/kairo_backend/scripts /app/scripts && \
    mkdir -p /app/model_cache /app/trace_data && \
    if [ -d /tmp/kairo_backend/model_cache ] && [ -f /tmp/kairo_backend/model_cache/kairo-embed-simple-gate/model_int8.onnx ]; then \
      cp -r /tmp/kairo_backend/model_cache/. /app/model_cache/; \
    else \
      python /app/scripts/fetch_model_cache.py --dest /app/model_cache; \
    fi && \
    rm -rf /tmp/kairo_backend && \
    chown -R 1000:1000 /app

USER 1000:1000
EXPOSE 10000
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 10000)}/healthz', timeout=3)"]

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --no-access-log"]
