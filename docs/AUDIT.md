# Audit and what changed

## Your three concerns — answered

| Concern | What was true | What I did |
|---|---|---|
| "3D mesh and point-cloud folders aren't integrated" | **Partly.** `PointCloudToMesh`'s Poisson solver was wired in (via a fragile `import backend` namespace trick), but its tuning controls/side-by-side view were not in the app, and **`StereoImage_to_pointCloud` (RAFT-Stereo) wasn't connected at all** — the app used OpenCV SGBM only. The viewer also loaded *either* the mesh *or* the cloud (`meshUrl \|\| plyUrl`). | RAFT-Stereo is now a selectable matcher through an adapter (protected folder untouched). Poisson parameters are exposed and re-meshable. Cloud + mesh load **together on one shared origin**, with a split view. Import is robust to the working directory. |
| "Bound to cracks" | Stages 3–4 and all copy/UI were crack-specific; demo mode fabricated a "94 % crack". | Three profiles: **3D reconstruction** (no analysis), **Surface deviation** (geometry only, any planar subject), **Crack detection** (old behaviour). Skipped stages are reported as `skipped`. Fabricated demo removed. |
| "UI" | Single viewer, crack wording, cream/sage theme. | New workspace: Points/Mesh/Wire, Photo/Depth/Normals, split view, measure (mm), section plane, screenshot, exports, re-mesh, source-image inspector. Palette built on the left-red/right-cyan stereo idea. |

## Bugs found (beyond the request)
1. **OOM kill:** the 1280×720 sample was killed at the mesh stage on a 4 GB machine (`orient_normals_consistent_tangent_plane` builds a graph over all points). Camera-oriented normals + a point cap: peak **≈ 0.38 GB**, Poisson 1.3 s.
2. **Calibration incompatibility:** the RAFT folder's own `calibration.*.example.json` was *rejected* by the backend; `doffs` was ignored; and a `baseline` in metres was silently read as millimetres (1000× scale error). New adapter handles K-matrix files, units, `doffs`, Middlebury `calib.txt`; ambiguous units are rejected.
3. **PyTorch hard import** meant the API could not start without ~1 GB of torch. Now optional; CI runs without it.
4. **Distributed finalizer** reported `point_count = 0` and always `mesh_status = "completed"`. It now uses measured values (`stage_meta.json`).
5. **Blocking cluster endpoints:** `/api/cluster/*` ran blocking Celery calls on the event loop (several seconds per poll), freezing the whole API. Now threadpooled; `/api/health` stays at 2–4 ms during polling.
6. **Stalled crack jobs** on workers without torch (fan-out tasks all raised). Coordinator now checks availability and finishes with geometric findings + `classifier_status: unavailable`.
7. `rediss://` (TLS) Redis URLs were rejected by Celery; fixed. Storage dir is now configurable (`SURFACE_STORAGE_DIR`). STL export needed triangle normals. Legacy route `inspection/:id` redirected to a literal `:id`.
8. **Retina bug (found from your screenshots):** the viewer passed device pixels to three.js's viewport (which expects CSS pixels), so on a 2× display the model rendered at double size and part of it fell outside the canvas. Fixed and re-tested by emulating a 2× display.
9. Viewer bugs caught only by running it in a real browser: Open3D `Float64` vertices cannot be uploaded to WebGL (every mesh was blank); PLY colours are `Uint8` flagged *normalized* (surfaces blown to white); split view left half empty.

## Measured, not claimed
- Backend tests: **233 pass with PyTorch installed** (0 skipped); 212 pass + torch-only modules skipped on the lean install. New: options, calibration formats/units, matchers, both meshers, profiles, remesh/export/delete, capabilities, both distributed paths, TLS URL, converters.
- Accuracy on the synthetic sample (analytic ground truth, SGBM): median depth error **4.5 mm @ 1.6 m (0.28 %)**, P90 8.7 mm.
- Real cluster (Redis + master + 2 worker processes, over HTTP): 4 mixed jobs in **18 s**, split across workers; all stage/skip/mesh fields correct.
- UI driven end-to-end in headless Chromium: upload → progress → workspace → depth view → split → measure (735.0 mm between two clicks) → images tab; no JS errors.

## ML features — what was and was not verified
- **Crack classifier: verified for real.** With PyTorch 2.15 (CPU) and the repo's `best_model_sdnet2018.pth`, a full job on the sample wall completes with
  `classifier=completed` and one `potential_crack` (p = 0.95) in the column containing the crack. The previously skipped 18 classifier tests pass.
- **RAFT-Stereo: plumbing verified, quality NOT verified.** The adapter loads a checkpoint (incl. the `module.` prefix), pads, runs CPU inference and
  returns a float32 disparity (regression test `test_raft_adapter.py`, uses a *random* checkpoint). I could not download the trained weights (Dropbox is blocked
  in my sandbox), so I have **not** seen RAFT produce a real depth map. Do this once on your machine: run `scripts/setup_ml.sh`, reconstruct a Middlebury pair
  with *SGBM* and with *RAFT-Stereo* and compare the depth views. If RAFT's result looks wrong, send me the pair.
- A dependency the old docs missed (`opt_einsum`) was found by this testing and added.

## Cluster routing (new)
Tested on a real Redis + master + two worker processes (`-Q celery` CPU worker, `-Q gpu` PyTorch worker): the SGBM job was handled by the CPU worker, the RAFT job by the GPU-queue worker.
A latent bug in `docker/entrypoint.sh` (an apostrophe inside a `${VAR:?msg}` made bash fail to parse it, so Docker workers could not start) was found by a syntax check and fixed.

## Not verified (no capability in my sandbox)
Docker builds/compose; real free hosts; ARM; Dropbox weight download inside `setup_ml.sh`; GPU/Apple-GPU use (RAFT runs on CPU unless CUDA exists); WebGL was software-rendered here
(your screenshots confirm it works on real hardware once the Retina fix is in).

## Known limitations / next steps
- No authentication; a single shared token protects worker routes.
- RAFT jobs now go to a dedicated `gpu` queue. The queue-worker count shown in the UI is best effort (a busy worker may not answer within 1 s).
- Crack-classification tile tasks still use the default queue, so every worker serving `celery` needs PyTorch if you use the `crack` profile in a cluster.
- Job state lives on the master's disk and in memory — a restart on ephemeral hosting loses jobs.
- Single-view stereo is 2.5D: Poisson invents surface beyond what was seen (trim slider helps); true all-round models need multiple views/registration (out of scope).
- 7 pre-existing ESLint warnings remain (0 errors).
