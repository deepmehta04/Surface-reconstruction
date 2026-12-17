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
8. Viewer bugs caught only by running it in a real browser: Open3D `Float64` vertices cannot be uploaded to WebGL (every mesh was blank); PLY colours are `Uint8` flagged *normalized* (surfaces blown to white); split view left half empty.

## Measured, not claimed
- Backend tests: **212 pass**, 1 module skipped (needs torch). New: options, calibration formats/units, matchers, both meshers, profiles, remesh/export/delete, capabilities, both distributed paths, TLS URL, converters.
- Accuracy on the synthetic sample (analytic ground truth, SGBM): median depth error **4.5 mm @ 1.6 m (0.28 %)**, P90 8.7 mm.
- Real cluster (Redis + master + 2 worker processes, over HTTP): 4 mixed jobs in **18 s**, split across workers; all stage/skip/mesh fields correct.
- UI driven end-to-end in headless Chromium: upload → progress → workspace → depth view → split → measure (735.0 mm between two clicks) → images tab; no JS errors.

## Not verified (no capability in my sandbox)
Docker builds/compose; real free hosts; ARM; **RAFT-Stereo** and the **PyTorch crack classifier** (no torch — the code paths are written defensively and report `unavailable`, but run them once yourself); WebGL was software-rendered, so check performance on a real GPU with a ~800 k-point cloud.

## Known limitations / next steps
- No authentication; a single shared token protects worker routes.
- RAFT jobs are not routed only to GPU workers (needs a Celery queue per capability).
- Job state lives on the master's disk and in memory — a restart on ephemeral hosting loses jobs.
- Single-view stereo is 2.5D: Poisson invents surface beyond what was seen (trim slider helps); true all-round models need multiple views/registration (out of scope).
- 7 pre-existing ESLint warnings remain (0 errors).
