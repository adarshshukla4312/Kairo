# Stage 1: Build isolated virtualenv (no compiler toolchain in runtime image)
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN grep -vE '^(pytest|ruff)' requirements.txt > requirements-prod.txt && \
    pip install --upgrade pip && \
    pip install -r requirements-prod.txt

# Stage 2: Hardened non-root runtime image
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    KAIRO_ENV=production \
    KAIRO_LOG_FORMAT=json \
    KAIRO_LOG_LEVEL=INFO \
    KAIRO_LOG_TO_FILE=false \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    ORT_INTRA_OP_NUM_THREADS=4 \
    TOKENIZERS_PARALLELISM=false

RUN groupadd --gid 10001 kairo && \
    useradd --uid 10001 --gid 10001 --create-home --shell /sbin/nologin kairo

WORKDIR /app

COPY --from=builder --chown=10001:10001 /opt/venv /opt/venv
COPY --chown=10001:10001 app ./app
COPY --chown=10001:10001 data ./data
COPY --chown=10001:10001 scripts ./scripts

RUN mkdir -p /app/model_cache /app/trace_data && \
    chown -R 10001:10001 /app/model_cache /app/trace_data

USER 10001:10001
EXPOSE 8000
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--no-access-log"]
