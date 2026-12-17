#!/usr/bin/env python3
"""
Turn the calibration that ships with public stereo datasets (or your own camera specs) into the
JSON this project accepts.

  python tools/convert_calibration.py middlebury  Adirondack-perfect/calib.txt  -o calibration.json
  python tools/convert_calibration.py kitti       calib_cam_to_cam.txt          -o calibration.json
  python tools/convert_calibration.py manual --baseline-mm 120 --focal-mm 4.0 \
         --sensor-width-mm 6.17 --width 1920 --height 1080                      -o calibration.json

Every output states its units explicitly, so a metres/millimetres mix-up cannot silently scale the model.
The result is validated with the backend's own parser before it is written.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]


def _load_formats():
    """Load the backend's dependency-free format module directly by path (no OpenCV/Open3D needed)."""
    spec = importlib.util.spec_from_file_location("calibration_formats", ROOT / "backend/app/pipeline/calibration_formats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def middlebury(text: str) -> Dict[str, Any]:
    return _load_formats().parse_middlebury_text(text)


def kitti(text: str, left: str = "02", right: str = "03") -> Dict[str, Any]:
    """
    KITTI ``calib_cam_to_cam.txt``: rectified projection matrices ``P_rect_XX`` (3x4, row-major).
    P = [fx 0 cx  -fx*Bx ; 0 fy cy 0 ; 0 0 1 0]  =>  baseline = (tx_left - tx_right) / fx   (metres).
    ``S_rect_XX`` holds the rectified image size.
    """
    vals: Dict[str, list] = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", v)
            if nums:
                vals[k.strip()] = [float(x) for x in nums]
    pl, pr = vals.get(f"P_rect_{left}"), vals.get(f"P_rect_{right}")
    if not pl or not pr or len(pl) != 12 or len(pr) != 12:
        raise ValueError(f"P_rect_{left}/P_rect_{right} (12 numbers each) not found in the KITTI file.")
    fx, cx, fy, cy = pl[0], pl[2], pl[5], pl[6]
    baseline_m = (pl[3] - pr[3]) / fx
    if baseline_m <= 0:
        raise ValueError("Computed a non-positive baseline; check which camera is left and which is right.")
    out: Dict[str, Any] = {
        "mode": "rectified",
        "K_left": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
        "K_right": [[pr[0], 0, pr[2]], [0, pr[5], pr[6]], [0, 0, 1]],
        "baseline": round(baseline_m, 6),
        "doffs": round(pr[2] - cx, 6),
        "units": "meters",
    }
    size = vals.get(f"S_rect_{left}")
    if size and len(size) == 2:
        out["image_size"] = [int(size[0]), int(size[1])]
    return out


def manual(baseline_mm: float, focal_mm: float, sensor_width_mm: float, width: int, height: int) -> Dict[str, Any]:
    """Pinhole camera pair from datasheet values. focal_px = focal_mm * image_width / sensor_width."""
    fpx = focal_mm * width / sensor_width_mm
    return {
        "mode": "rectified",
        "baseline_distance_mm": baseline_mm,
        "focal_length_px": round(fpx, 3),
        "principal_point": [width / 2, height / 2],
        "image_width": width,
        "image_height": height,
        "notes": f"Computed from datasheet values: f={focal_mm} mm, sensor width={sensor_width_mm} mm. "
                 "Only valid for images that are already rectified (or taken with a rig that keeps the optical axes parallel).",
    }


def validate(data: Dict[str, Any]) -> str:
    fmt = _load_formats()
    native, source, _ = fmt.normalize_calibration_dict(data)
    b = native.get("baseline_distance_mm") or (sum(v * v for v in native["T"]) ** 0.5 if "T" in native else None)
    return f"{source}, baseline {b:.2f} mm" if b else source


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("middlebury"); m.add_argument("calib_txt", type=Path)
    k = sub.add_parser("kitti"); k.add_argument("calib_cam_to_cam", type=Path)
    k.add_argument("--left", default="02"); k.add_argument("--right", default="03")
    n = sub.add_parser("manual")
    n.add_argument("--baseline-mm", type=float, required=True)
    n.add_argument("--focal-mm", type=float, required=True)
    n.add_argument("--sensor-width-mm", type=float, required=True)
    n.add_argument("--width", type=int, required=True)
    n.add_argument("--height", type=int, required=True)
    for p in (m, k, n):
        p.add_argument("-o", "--output", type=Path, default=Path("calibration.json"))
    a = ap.parse_args(argv)

    try:
        if a.cmd == "middlebury":
            data = middlebury(a.calib_txt.read_text())
        elif a.cmd == "kitti":
            data = kitti(a.calib_cam_to_cam.read_text(), a.left, a.right)
        else:
            data = manual(a.baseline_mm, a.focal_mm, a.sensor_width_mm, a.width, a.height)
        summary = validate(data)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    a.output.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {a.output}  ({summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
