# Test data: stereo pairs and calibration JSON

The app needs **a rectified left/right pair** plus a **calibration** with baseline and focal length.
Calibration can be: our native JSON, a K-matrix JSON (with `units`), or a Middlebury `calib.txt` (uploaded as-is).

## 1. Middlebury Stereo 2014 — best first test (verified)
<https://vision.middlebury.edu/stereo/data/scenes2014/> — each `*-perfect` scene folder has `im0.png`, `im1.png`, `calib.txt`
(e.g. `Adirondack-perfect`). Baseline is in **millimetres**; depth is `Z = baseline·f / (d + doffs)`, which Surface implements.

1. Download a `*-perfect` scene (about 6 MP full-size).
2. Upload `im0.png` as **Left**, `im1.png` as **Right**, and `calib.txt` as calibration.
   Or make JSON: `python tools/convert_calibration.py middlebury calib.txt -o calibration.json`
3. Leave *Working resolution* on Balanced; the image is shrunk and intrinsics/`doffs`/`ndisp` are rescaled for you.

## 2. KITTI Stereo (driving scenes)
<https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo> — use the `calib_cam_to_cam.txt` from the raw-data calibration.
```bash
python tools/convert_calibration.py kitti calib_cam_to_cam.txt -o calibration.json   # cams 02/03, baseline ≈ 0.53 m
```
The converter follows the devkit's documented `P_rect_02/03` layout and is unit-tested on devkit-style numbers;
I could not download a real KITTI file in my sandbox, so tell me if one fails.

## 3. Your own camera
- **Two identical cameras on a rigid bar:** measure the baseline, then
  `python tools/convert_calibration.py manual --baseline-mm 120 --focal-mm 4.0 --sensor-width-mm 6.17 --width 1920 --height 1080`
  Only valid if the pair is (nearly) rectified. For real accuracy calibrate with OpenCV's `stereoCalibrate` and supply
  the raw-rig JSON (`K_left`, `K_right`, `D_*`, `R_left_to_right`, `T_left_to_right`, `units`) — see `StereoImage_to_pointCloud/calibration.stereo.example.json`.
- One phone moved sideways is *not* a calibrated stereo pair; scale will be wrong.

## 4. Built-in and quick smoke tests
- `public/samples/` (+ **Use bundled sample** in the UI): synthetic concrete wall with analytic ground truth
  (baseline 120.5 mm, f = 900 px, wall ≈ 1.6 m). Measured on it: median depth error **4.5 mm (0.28 %)**, 90th percentile 8.7 mm, 87.5 % valid pixels (SGBM).
- `python scripts/generate_genuine_stereo_pair.py` regenerates it.
- OpenCV ships real pairs (`aloeL.jpg/aloeR.jpg`, `tsukuba_l.png/tsukuba_r.png`) in `samples/data` on GitHub. They have **no calibration**,
  so any numbers you pair with them are assumptions: use only to check the pipeline runs, never to claim metric accuracy.

## Other datasets worth exploring (not verified here)
ETH3D two-view, DrivingStereo, Scene Flow, InStereo2K. Check each one's calibration format, then add a converter case in
`tools/convert_calibration.py` (about 20 lines) or write a K-matrix JSON by hand.

## Calibration JSON cheat-sheet
```jsonc
{ "baseline_distance_mm": 120.5, "focal_length_px": 900 }            // native
{ "mode":"rectified", "K_left":[[f,0,cx],[0,f,cy],[0,0,1]], "baseline":0.12, "units":"meters", "doffs":0 }
```
A `baseline` without `units` that looks like metres (< 2) is **rejected on purpose** — silently guessing would scale the model by 1000×.
