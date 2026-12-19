#!/usr/bin/env bash
# One command to enable the two ML features:
#   * crack classifier  (needs PyTorch; the model file backend/model_store/best_model_sdnet2018.pth is already in the repo)
#   * RAFT-Stereo       (needs PyTorch + the RAFT-Stereo source [included] + the trained weights [downloaded here])
#
#   bash scripts/setup_ml.sh            # macOS / Linux, uses the Python on your PATH (activate your venv first!)
#   bash scripts/setup_ml.sh --cpu      # Linux without an NVIDIA GPU: smaller CPU-only PyTorch
#
# Safe to re-run: it skips whatever is already present.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python3}"
RAFT_DIR="StereoImage_to_pointCloud/RAFT-Stereo"
CKPT="$RAFT_DIR/models/raftstereo-middlebury.pth"
WEIGHTS_URL="https://www.dropbox.com/scl/fi/5khx1bhz84dapi8vtwapg/models.zip?rlkey=ggddrn1du1iiq6mgc2dsdpmwi&dl=1"  # from RAFT-Stereo's own download_models.sh

echo "== Python: $($PY --version) at $(command -v $PY)"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ] && [ -t 0 ] && [ -z "${SURFACE_ML_NONINTERACTIVE:-}" ]; then
  echo "[!] No virtual environment is active. Activate the one you run the backend in first, e.g.:  source backend/venv/bin/activate"
  echo "    (Continuing would install into your global Python.) Press Ctrl+C to stop, or Enter to continue."; read -r _
fi

echo "== 1/3  PyTorch + RAFT dependencies"
if "$PY" -c "import torch, torchvision, opt_einsum, tqdm, PIL" 2>/dev/null; then
  echo "   already installed"
else
  if [ "${1:-}" = "--cpu" ]; then
    "$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    "$PY" -m pip install opt_einsum tqdm pillow
  else
    "$PY" -m pip install torch torchvision opt_einsum tqdm pillow   # macOS wheels are CPU/Apple-GPU builds (~100 MB)
  fi
fi

echo "== 2/3  RAFT-Stereo source"
if [ ! -f "$RAFT_DIR/core/raft_stereo.py" ]; then
  git clone --depth 1 https://github.com/princeton-vl/RAFT-Stereo.git "$RAFT_DIR"
else
  echo "   present ($RAFT_DIR)"
fi

echo "== 3/3  RAFT-Stereo trained weights"
if [ -f "$CKPT" ]; then
  echo "   present ($CKPT)"
else
  mkdir -p "$RAFT_DIR/models"
  TMP="$(mktemp -d)"
  echo "   downloading (a few hundred MB)..."
  if ! curl -L --fail --progress-bar "$WEIGHTS_URL" -o "$TMP/models.zip"; then
    echo
    echo "[!] Could not download the RAFT-Stereo weights automatically (no internet, or the link changed)."
    echo "    Do it by hand: open the RAFT-Stereo README (https://github.com/princeton-vl/RAFT-Stereo), follow its"
    echo "    'Required Data / pretrained models' link, and put raftstereo-middlebury.pth into:"
    echo "      $RAFT_DIR/models/"
    echo "    Then re-run this script (or just restart the backend). Everything else is already set up."
    rm -rf "$TMP"; WEIGHTS_FAILED=1
  fi
  if [ -z "${WEIGHTS_FAILED:-}" ]; then
  unzip -q -o "$TMP/models.zip" -d "$TMP/x"
  FOUND="$(find "$TMP/x" -name 'raftstereo-middlebury.pth' | head -n1)"
  if [ -z "$FOUND" ]; then
    echo "[!] raftstereo-middlebury.pth not found in the download. Contents:"; find "$TMP/x" -name '*.pth'; exit 1
  fi
  # keep every checkpoint that came with the zip, flat, in models/
  find "$TMP/x" -name '*.pth' -exec cp {} "$RAFT_DIR/models/" \;
  rm -rf "$TMP"
  fi
fi

echo
echo "== Verifying what the app will see"
PYTHONPATH=backend:. "$PY" - <<'PY'
from app.pipeline.matchers import matcher_status
from app.pipeline.damage import classifier_availability
m = matcher_status()
ok, why = classifier_availability()
print("  SGBM            :", "ready" if m["sgbm"]["available"] else "unavailable")
print("  RAFT-Stereo     :", "ready" if m["raft"]["available"] else "NOT ready -> " + str(m["raft"]["unavailable_reason"]))
print("  Crack classifier:", "ready" if ok else "NOT ready -> " + str(why))
PY
echo
echo "Done. Restart the backend (and any workers) so they pick this up."
