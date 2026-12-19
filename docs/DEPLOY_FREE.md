# Deploying Surface for free (as a real distributed system)

Surface = **web UI** + **master API** + **Redis queue** + **N workers**. Workers only make *outbound*
connections (to Redis and to the master's HTTPS URL), so they can run anywhere: a classmate's laptop,
a free VM, a Kaggle GPU notebook.

```
 browser ──HTTPS──▶ Master API (+ serves the UI)  ◀──HTTPS (artifacts, results)──┐
                         │  enqueue                                               │
                         ▼                                                        │
                     Redis (broker) ◀──────── pull jobs ────────  Worker 1 … N ──┘
```

## What I checked (December 2026) — and what it means for you

| Service | Finding | Consequence |
|---|---|---|
| **Render free web service** | 512 MB RAM, sleeps after 15 min, wipes its disk on every sleep/restart; free Key Value is in-memory (restarts lose data) | Fine as the API/UI host (Path D). Use an external Redis, export results quickly. |
| **Hugging Face Spaces** | Docker/Gradio Spaces now need a **paid plan to create**; only *Static* Spaces are free. | Do **not** plan on a free HF Docker Space for the master. (Static Spaces can host the UI.) |
| **Cloudflare Pages** | Free, unlimited bandwidth, 500 builds/month, **25 MiB max per file**. | Perfect for the UI. Our demo model files are 4–5 MB. |
| **Cloudflare quick tunnel** (`cloudflared tunnel --url …`) | Free, no account, but **no uptime guarantee** and a **new random hostname every start**. | Great for demos. If the URL changes, paste the new one in the UI's Settings (top-right) and in remote workers' `SURFACE_MASTER_URL`. |
| **Oracle Cloud Always Free** | Oracle's pages still list 4 OCPU / 24 GB Ampere A1, but InfoQ (Jul 2026) reports a cut to 2 OCPU / 12 GB. Needs a credit card; capacity can be scarce. | Either size is plenty. **ARM caveat below.** |
| **Open3D on ARM** | On Linux aarch64, PyPI only has Open3D **0.16 for Python 3.10** (nothing for 3.11/3.12). | On Oracle A1 build with `--build-arg PY_VERSION=3.10`. I could not test this combination. |
| **Redis** | Redis Cloud free plan (~30 MB, no card) fits a queue. Upstash free is 500 K commands/month — *my inference*: Celery's idle polling would use that up quickly. | Use Redis Cloud free, or run Redis yourself (compose does). |
| **Kaggle / Colab** | Free GPU notebooks exist but are session-limited and sleep. | Fine as an *optional* RAFT-Stereo worker, not as the master. |

Verify limits again at sign-up; free tiers change often.

## Path A — zero cost, no credit card (recommended for the demo)

You need one computer with Docker (the "master machine").

1. **Cluster on your machine**
   ```bash
   cp .env.deploy.example .env          # put a real token in SURFACE_WORKER_TOKEN
   docker compose up --build --scale worker=3
   ```
   Open <http://localhost:8000>. The **Cluster** tab lists every worker (named `worker@<container>`) as it pulls jobs.
   (Add `WITH_ML=1` in `.env` to bake PyTorch + the crack classifier into the image. RAFT-Stereo additionally needs its trained weights: download them once with `scripts/setup_ml.sh` on any machine, then mount the folder into the worker with `-v $PWD/StereoImage_to_pointCloud/RAFT-Stereo/models:/srv/StereoImage_to_pointCloud/RAFT-Stereo/models`.)

2. **Make it reachable** (only if others must use it)
   ```bash
   cloudflared tunnel --url http://localhost:8000      # prints https://<random>.trycloudflare.com
   ```
   Because the master serves the UI itself, that one URL is the whole app: no CORS, nothing else to host.

3. **(Optional) UI on Cloudflare Pages** — if you want a stable UI address:
   - New Pages project → connect the repo → build command `npm run build`, output `dist`.
   - Leave `VITE_API_BASE_URL` empty and set the backend in the UI (Settings → Backend URL) — handy
     because the tunnel URL changes.
   - On the master set `SURFACE_CORS_ORIGINS=https://<your-project>.pages.dev`.
   - SPA routing works out of the box (`public/_redirects`; `vercel.json` for Vercel).

4. **Add workers on other machines** (this is the "distributed" part)
   - Create a free Redis Cloud database; copy its URL (`rediss://default:PASSWORD@HOST:PORT/0` for TLS or `redis://…`).
     Point the **master** at it too (`REDIS_URL`) instead of the compose Redis.
   - On each extra machine:
     ```bash
     docker run --rm -e ROLE=worker -e REDIS_URL='rediss://…' \
       -e SURFACE_MASTER_URL='https://<master-url>' -e SURFACE_WORKER_TOKEN='<same token>' \
       -e SURFACE_WORKER_NAME=alice-laptop surface
     ```
   - Without Docker: `pip install -r backend/requirements-core.txt`, then
     `SURFACE_EXECUTION=celery PYTHONPATH=backend:. python -m celery -A app.celery_app worker --pool=solo`.

**Limits of Path A:** the master machine must stay on; a quick-tunnel URL changes on restart; job files live on that machine's disk.

## Path B — always-on master on a free VM (Oracle Always Free)
Create an Ampere A1 instance (Ubuntu), install Docker, then `docker compose up -d --build` with
`--build-arg PY_VERSION=3.10` (see the ARM caveat). Open port 8000 in the VCN security list, or put
`cloudflared` in front of it. Because the VM is always on, a **named** Cloudflare tunnel / your own domain
gives a stable URL for all workers.

## Path C — GPU worker on Kaggle/Colab (optional, for RAFT-Stereo)
Enable *Internet* in the notebook, then:
```bash
git clone <your repo> && cd <repo>
export REDIS_URL=… SURFACE_MASTER_URL=… SURFACE_WORKER_TOKEN=… SURFACE_WORKER_NAME=kaggle-t4
bash scripts/setup_gpu_worker.sh
```
The script clones the RAFT-Stereo source (git-ignored in this repo by design) and tries to download the weights; if the download fails it tells you where to put `raftstereo-middlebury.pth` by hand. Jobs that request
RAFT only succeed on a node that has PyTorch + weights, so keep such nodes few and know which they are.
RAFT jobs are routed to a dedicated **`gpu` queue**, so a CPU worker can never pick one up by mistake. The full step-by-step is in
[`KAGGLE_GPU.md`](KAGGLE_GPU.md) (ready-made notebook: `notebooks/kaggle_gpu_worker.ipynb`).

## Path D — master on Render (free) + external Redis + Kaggle GPU worker
Verified Render free-tier facts (Dec 2026): **512 MB RAM / 0.1 CPU**, sleeps after **15 idle minutes** (about a minute to wake),
**ephemeral filesystem wiped on every spin-down/restart/redeploy**, 750 free instance hours per month. Measured memory of the master:
~75 MB for the API, +150 MB the first time Open3D is used for an export, ~300 MB peak for a re-mesh with the `SURFACE_LOW_MEMORY=1`
clamp (depth ≤ 7, ≤ 100 k points). It fits, with little headroom; the master runs **no** stereo pipeline in Celery mode.
Set `SURFACE_EXECUTION=celery`, `SURFACE_LOW_MEMORY=1`, `SURFACE_MAX_UPLOAD_MB=15`, `REDIS_URL`, `SURFACE_WORKER_TOKEN`. Details: [`KAGGLE_GPU.md`](KAGGLE_GPU.md).

## Operating notes
- **Disk is ephemeral** on most free hosts. Export what you need (GLB/PLY); use the Projects page to delete old jobs.
- **Memory:** measured peak ≈ 0.35–0.4 GB for a 1280×720 pair (it used to be OOM-killed above 4 GB — see AUDIT.md).
  Larger inputs are down-scaled to 1280 px by default; raising "Working resolution" raises RAM roughly with pixels × disparities.
- **Security:** worker endpoints are protected only by `SURFACE_WORKER_TOKEN`; use a long random value and HTTPS.
  There is no user login — don't expose a master you care about to the open internet without adding one.
- Uploads are limited by `SURFACE_MAX_UPLOAD_MB` (default 60 per file).

## Not tested here (be honest with your examiners)
Docker image builds, compose, Cloudflare/Redis Cloud/Oracle/Kaggle themselves, ARM, RAFT-Stereo, and the PyTorch crack
classifier (no torch in my sandbox). **Tested for real:** the API, both worker paths, and a live
master + 2 worker processes + Redis cluster over HTTP (see AUDIT.md).
