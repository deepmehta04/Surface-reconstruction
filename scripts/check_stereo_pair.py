#!/usr/bin/env python3
"""
Check a stereo pair BEFORE running the pipeline.

Usage (from the repo root):
  python scripts/check_stereo_pair.py --left L.jpg --right R.jpg --calib calibration.json
  python scripts/check_stereo_pair.py --left L.jpg --right R.jpg --fx 900 --baseline-mm 120

It reports: image size and EXIF rotation, vertical misalignment, surface texture, the disparity
search range it will use, how much of the overlap produced a disparity, how many of those
disparities are self-consistent, and a PASS / WARN / FAIL verdict with plain-language advice.
It writes disparity_check.png next to the output folder so you can look at the result:
a good map is mostly smooth colour; mostly dark or speckled means the pair is not usable.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

import cv2  # noqa: E402
from PIL import Image  # noqa: E402

from app.pipeline.calibration_parser import parse_calibration  # noqa: E402
from app.pipeline.rectification import prepare_and_rectify  # noqa: E402
from app.pipeline.stereo import compute_stereo_sgbm_adaptive  # noqa: E402
from app.pipeline.stereo_quality import (  # noqa: E402
    assess_stereo_quality,
    estimate_vertical_misalignment,
)


def exif_orientation(path: Path) -> int:
    try:
        with Image.open(path) as image:
            return int(image.getexif().get(0x0112, 1))
    except Exception:
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a stereo pair before 3D reconstruction.")
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--calib", type=Path, help="Calibration JSON in the app's format (optional).")
    parser.add_argument("--fx", type=float, help="Focal length in pixels (used if no --calib).")
    parser.add_argument("--baseline-mm", type=float, help="Camera baseline in mm (used if no --calib).")
    parser.add_argument("--min-depth-mm", type=float, default=300.0)
    parser.add_argument("--out", type=Path, default=Path("stereo_check"))
    args = parser.parse_args()

    for path in (args.left, args.right):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    left, right = cv2.imread(str(args.left)), cv2.imread(str(args.right))   # OpenCV applies EXIF rotation
    if left is None or right is None:
        parser.error("Could not decode one of the images.")
    print(f"Left : {left.shape[1]}x{left.shape[0]} px (EXIF orientation tag {exif_orientation(args.left)})")
    print(f"Right: {right.shape[1]}x{right.shape[0]} px (EXIF orientation tag {exif_orientation(args.right)})")
    if left.shape != right.shape:
        print("FAIL: the two images have different sizes.")
        return 1

    fx, baseline = args.fx, args.baseline_mm
    if args.calib:
        raw = args.calib.read_bytes()
        calibration, _ = parse_calibration(raw_content=raw, file_name=args.calib.name,
                                           image_width=left.shape[1], image_height=left.shape[0])
        rect = prepare_and_rectify(left, right, calibration)
        left, right, fx, baseline = rect.rectified_left, rect.rectified_right, rect.fx, rect.baseline_mm
        print(f"Calibration OK: fx={fx:.1f} px, baseline={baseline:.1f} mm (images rectified as the pipeline would)")

    disparity, vis, info = compute_stereo_sgbm_adaptive(
        left, right, fx_px=fx, baseline_mm=baseline, min_depth_mm=args.min_depth_mm)
    quality = assess_stereo_quality(
        left, disparity, estimate_vertical_misalignment(info.matches, left.shape[1]), info.disparity_range_full_res)

    args.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out / "disparity_check.png"), vis)
    (args.out / "quality.json").write_text(json.dumps(quality.to_dict(), indent=2), encoding="utf-8")

    r = info.disparity_range_full_res
    print(f"\nDisparity range used : {r.min_disparity}-{r.max_disparity} px (from {r.source}, {r.n_matches} feature matches)")
    print(f"Vertical misalignment: {quality.vertical_misalignment_px if quality.vertical_misalignment_px is not None else 'unknown (too few matches)'} px  (should be below 1.5)")
    print(f"Surface texture      : {quality.texture_fraction:.0%} of pixels usable  (want above 25%)")
    print(f"Valid disparity      : {quality.valid_fraction:.0%} of the overlapping image  (want above 40%)")
    print(f"Consistent disparity : {quality.coherent_fraction:.0%} of valid pixels  (want above 70%)")
    print(f"\nVERDICT: {quality.verdict.upper()}")
    for message in quality.messages:
        print(f"  - {message}")
    print(f"\nLook at {args.out / 'disparity_check.png'}: mostly smooth colour is good; dark or speckled is not.")
    return 1 if quality.verdict == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
