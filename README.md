# Surface — calibrated stereo → measured 3D

Upload a **left/right stereo pair + calibration** and get a metric **point cloud** and **mesh** (millimetres) you can
rotate, section, measure and export (GLB / OBJ / STL / PLY / XYZ). Works for any subject; crack/deviation analysis is
optional. Runs locally or on a distributed Celery + Redis worker cluster.

* **Matchers:** OpenCV SGBM (default) · RAFT-Stereo (optional, needs PyTorch + weights)
* **Meshing:** Poisson (smooth, watertight) · depth-grid (fast, keeps edges); rebuild any time without re-matching
* **Analysis profiles:** `reconstruction` · `surface` (plane deviation) · `crack` (deviation + neural classifier)
* **Calibration:** native JSON, K-matrix JSON with units/`doffs`, Middlebury `calib.txt`

## Quick start
```bash
# backend (lean, no PyTorch needed)
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements-core.txt
# frontend
npm ci && VITE_SAME_ORIGIN=1 npm run build
# one process serves API + UI on http://localhost:8000
SURFACE_STATIC_DIR=$PWD/dist PYTHONPATH=backend:. python -m uvicorn app.main:app --port 8000
```
(For UI development instead: `npm run dev` with `VITE_API_BASE_URL=http://localhost:8000` in `.env.local`.)

### Turn on RAFT-Stereo and the crack classifier (optional, one command)
```bash
source backend/venv/bin/activate        # the environment you run the backend in
bash scripts/setup_ml.sh                # installs PyTorch, downloads the RAFT-Stereo weights, verifies both
```
The crack model (`backend/model_store/best_model_sdnet2018.pth`) is already in the repo. The script installs PyTorch, clones the RAFT-Stereo source into
`StereoImage_to_pointCloud/RAFT-Stereo/` (that folder's own `.gitignore` keeps it out of Git, by design) and downloads the trained weights (large, also not committed). Restart the backend afterwards; the **Reconstruct** page
then enables both options. On a Mac, RAFT-Stereo runs on the CPU (slow but works; it is limited to 800 px internally).

Cluster on one machine: `cp .env.deploy.example .env && docker compose up --build --scale worker=3`.

## Docs
* [`docs/DEPLOY_FREE.md`](docs/DEPLOY_FREE.md) — free, distributed deployment (verified limits, three paths)
* [`docs/TEST_DATA.md`](docs/TEST_DATA.md) — where to get stereo pairs + calibration, converters
* [`docs/AUDIT.md`](docs/AUDIT.md) — what was wrong, what changed, what is measured vs untested
* [`docs/cluster_deployment.md`](docs/cluster_deployment.md) — original cluster notes

## Tests
`PYTHONPATH=. pytest backend/tests -q` (PyTorch-only tests are skipped automatically) · `npm run lint && npm run build`

Protected modules (`StereoImage_to_pointCloud/`, `PointCloudToMesh/`) are used through adapters and were not modified.
Geometry is measured; findings are indicators, not structural certification.
