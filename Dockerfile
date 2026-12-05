# Production container for the Voice-Agent Safety & Invariant Verification Engine.
# Pinned base image + pinned requirements => reproducible build.
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first for layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY tests ./tests
RUN mkdir -p /app/artifacts

# Default: end-to-end run (sample audit + adversarial stress + 100k-call benchmark).
# Exit code is non-zero if any critical invariant is missed.
CMD ["python", "-m", "src.main"]
