#!/usr/bin/env bash
# Turn a Kaggle / Colab / any GPU box into a Surface worker that can offer RAFT-Stereo and the crack model.
# Needs only OUTBOUND internet: it talks to the master over HTTPS and to Redis over TCP/TLS.
#
#   export REDIS_URL='rediss://default:PASSWORD@HOST:PORT/0'
#   export SURFACE_MASTER_URL='https://your-master.example.com'
#   export SURFACE_WORKER_TOKEN='the same token as the master'
#   export SURFACE_WORKER_NAME='kaggle-t4'
#   bash scripts/setup_gpu_worker.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

pip install -q -r backend/requirements-core.txt
python - <<'PY' || pip install -q torch torchvision
import importlib.util, sys
sys.exit(0 if importlib.util.find_spec("torch") else 1)   # Kaggle/Colab already ship PyTorch
PY

RAFT_DIR="StereoImage_to_pointCloud/RAFT-Stereo"
if [ ! -d "$RAFT_DIR" ]; then
  git clone --depth 1 https://github.com/princeton-vl/RAFT-Stereo.git "$RAFT_DIR"
fi
CKPT="$RAFT_DIR/models/raftstereo-middlebury.pth"
if [ ! -f "$CKPT" ]; then
  echo "[!] RAFT-Stereo weights not found at $CKPT"
  echo "    Download raftstereo-middlebury.pth from the RAFT-Stereo authors' Google Drive folder (link in"
  echo "    StereoImage_to_pointCloud/README.md) and place it there. Without it this worker still serves SGBM jobs."
fi

export SURFACE_EXECUTION=celery PYTHONPATH="backend:."
exec python -m celery -A app.celery_app worker --pool=solo --loglevel=info -n "${SURFACE_WORKER_NAME:-gpu-worker}@%h"
