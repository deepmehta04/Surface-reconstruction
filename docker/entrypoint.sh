#!/usr/bin/env bash
# ROLE=master (default): API + web UI. ROLE=worker: Celery worker that pulls jobs from Redis.
set -euo pipefail

ROLE="${ROLE:-master}"

case "$ROLE" in
  master)
    exec python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers
    ;;
  worker)
    export SURFACE_EXECUTION=celery
    : "${SURFACE_MASTER_URL:?SURFACE_MASTER_URL is required for workers (master public URL)}"
    : "${SURFACE_WORKER_TOKEN:?SURFACE_WORKER_TOKEN is required for workers}"
    : "${REDIS_URL:?REDIS_URL is required for workers}"
    exec python -m celery -A app.celery_app worker --pool=solo \
        --loglevel="${CELERY_LOG_LEVEL:-info}" -n "${SURFACE_WORKER_NAME:-worker}@%h"
    ;;
  *)
    echo "Unknown ROLE '$ROLE' (use master or worker)" >&2
    exit 2
    ;;
esac
