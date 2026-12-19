# Free GPU worker on Kaggle (for RAFT-Stereo)

```
 Users ──▶ Render: Surface master (UI + API)  ◀── HTTPS ──┐   downloads images, uploads results
                    │ enqueue                              │
                    ▼                                      │
              Redis (external, free)  ──── jobs ────▶  Kaggle notebook: Celery worker + PyTorch + RAFT-Stereo (T4 GPU)
```
Queues: RAFT-Stereo jobs go to the **`gpu`** queue, everything else to **`celery`**. The Kaggle notebook serves both
(`CELERY_QUEUES=celery,gpu`). If you add a CPU worker later (`-Q celery`), it takes the SGBM jobs and Kaggle only the RAFT ones.

## What Kaggle gives you (checked November 2026 — confirm on your Settings page)
| | |
|---|---|
| GPU | **T4 ×2** (about 15–16 GB each) or P100 |
| Quota | about **30 GPU hours per week** (your exact figure is shown in Settings) |
| Session | up to **12 hours**, then it stops |
| Idle timeout | two Kaggle docs pages disagree (20 vs 60 min); assume the shorter |
| Needs | **phone verification** (for both GPU and internet) |
| Disk | ~20 GB in `/kaggle/working`; everything else vanishes with the session |

**Consequence:** the Kaggle worker is **not always on**. While it is stopped, RAFT jobs wait in the queue (and, if it is your only
worker, so do SGBM jobs). Treat this as "a demo that works while your notebook is running", or add an always-on CPU worker.

## One-time setup
1. **Verify your phone** (Kaggle → Settings → Phone verification).
2. **Redis reachable from both Render and Kaggle.** Create a free Redis Cloud database (≈30 MB is plenty) and copy its URL:
   `redis://default:PASSWORD@HOST:PORT/0` (or `rediss://…` if TLS is enabled; our Celery setup adds the certificate option for you).
   *Render's own free Key Value is in-memory and restarts at any time (data lost); I could not confirm that it accepts outside
   connections on the free plan, so I recommend an external Redis for both sides.*
3. **Master settings on Render** (Environment tab), then redeploy:
   | Variable | Value |
   |---|---|
   | `SURFACE_EXECUTION` | `celery` |
   | `REDIS_URL` | your Redis URL |
   | `SURFACE_WORKER_TOKEN` | a long random string (`python -c "import secrets;print(secrets.token_urlsafe(32))"`) |
   | `SURFACE_LOW_MEMORY` | `1` (free instances have 512 MB) |
   | `SURFACE_MAX_UPLOAD_MB` | `15` (uploads are read into RAM) |
4. **Push this repo to GitHub** (public is easiest; a private repo needs a token in the clone URL).
5. **Create the Kaggle notebook**: New Notebook → *File → Import Notebook* → upload `notebooks/kaggle_gpu_worker.ipynb`.
   - Right panel: **Accelerator → GPU T4**, **Internet → On**.
   - *Add-ons → Secrets*: add `REDIS_URL`, `SURFACE_MASTER_URL` (`https://<your-service>.onrender.com`), `SURFACE_WORKER_TOKEN`, and tick each to attach it.
   - In cell 2 set `REPO_URL` to your repository.

## Each time you want the worker online
Run the cells top to bottom:
1. checks GPU + internet · 2. loads settings from Secrets · 3. clones the repo, installs dependencies, fetches RAFT-Stereo + weights
· 4. tests Redis and the master (Render may need about a minute to wake up) · 5. **starts the worker and keeps running**.

Then in the Surface web app choose **RAFT-Stereo** on the Reconstruct page. The Cluster page lists `kaggle-t4@…` as online.
When Kaggle stops the session, re-run the cells.

## If something goes wrong
| Symptom | Likely cause |
|---|---|
| Cell 1 says `NO GPU` or `internet: OFF` | Set the accelerator / internet in the right panel (needs phone verification), then restart the session |
| Cell 3 fails on a `pip` conflict | Kaggle's preinstalled packages changed; send me the first error line |
| Cell 4: Redis `ping` times out | The Redis host/port may be blocked from Kaggle, or the URL/password is wrong. I could not test Kaggle's outbound-port policy |
| Cell 4: master never answers | Render is asleep (up to ~1 min) or the URL in `SURFACE_MASTER_URL` is wrong |
| Job stays *queued* | No worker is consuming the `gpu` queue right now (notebook stopped?) |
| RAFT job fails with "zero valid pixels" | Weights missing or wrong: re-run cell 3 and read its output for the weights step |
| `CUDA out of memory` | Lower *Working resolution* to Fast/Balanced |

## Honest limits
- **Not tested on Kaggle itself** (my sandbox has no access). I tested the same worker code on a real Redis + master + two workers
  (one on each queue) and the notebook's Python cells compile; the Kaggle-specific parts (Secrets, outbound ports, dependency conflicts) are unverified.
- The trained RAFT weights come from the RAFT-Stereo authors' Dropbox link inside `scripts/setup_ml.sh`; if it ever stops working, download
  `raftstereo-middlebury.pth` manually and attach it as a Kaggle Dataset, then copy it to `StereoImage_to_pointCloud/RAFT-Stereo/models/`.
- **Render's free filesystem is wiped whenever the service sleeps (15 idle minutes), restarts or redeploys.** Finished results disappear with it:
  *export (GLB/PLY) what you need straight away.* An uptime pinger every ~10 minutes keeps it awake, but Render may still restart it at any time.
- Colab can play the same role (same script, `Runtime → T4 GPU`), but Kaggle publishes its quota, so I recommend Kaggle.
