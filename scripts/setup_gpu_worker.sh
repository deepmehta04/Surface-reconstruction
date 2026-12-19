#!/usr/bin/env bash
# Turn a Kaggle / Colab / any GPU box into a Surface worker that serves RAFT-Stereo (queue "gpu") and normal jobs (queue "celery").
# Needs only OUTBOUND internet: HTTPS to the master and TCP to Redis.
#
#   export REDIS_URL='rediss://default:PASSWORD@HOST:PORT/0'
#   export SURFACE_MASTER_URL='https://your-master.onrender.com'
#   export SURFACE_WORKER_TOKEN='the same token as the master'
#   export SURFACE_WORKER_NAME='kaggle-t4'
#   bash scripts/setup_gpu_worker.sh                  # install + download weights + start the worker
#   bash scripts/setup_gpu_worker.sh --prepare-only   # install + download weights, then stop (the Kaggle notebook uses this)
#
# CELERY_QUEUES (default "celery,gpu"): use "gpu" for a GPU-only worker.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

pip install -q -r backend/requirements-core.txt
SURFACE_ML_NONINTERACTIVE=1 bash scripts/setup_ml.sh      # PyTorch (kept if present), RAFT source + weights

[ "${1:-}" = "--prepare-only" ] && { echo "Prepared. Start the worker with the notebook's last cell or run this script without the flag."; exit 0; }

export SURFACE_EXECUTION=celery PYTHONPATH="backend:."
exec python -m celery -A app.celery_app worker --pool=solo --loglevel=info \
     -Q "${CELERY_QUEUES:-celery,gpu}" -n "${SURFACE_WORKER_NAME:-gpu-worker}@%h"
