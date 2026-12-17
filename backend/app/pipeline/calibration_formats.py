"""
Calibration format adapter.

WHY: public stereo datasets and the team's own ``StereoImage_to_pointCloud`` module
describe cameras differently from the backend's native contract
(``baseline_distance_mm`` + ``focal_length_px``). Before this adapter, a perfectly
valid file such as ``calibration.rectified.example.json`` was REJECTED, and a baseline
given in metres was silently treated as millimetres (a 1000x scale error).

``normalize_calibration_dict`` turns every supported flavour into the native keys,
converting all lengths to MILLIMETRES, and records where it came from.

Supported:
  1. Native            : baseline_distance_mm / focal_length_px (mm assumed, as before)
  2. K-matrix rectified: {"mode":"rectified","K_left":..,"baseline":..,"doffs":..,"units":..}
  3. K-matrix raw rig  : {"mode":"stereo","K_left","K_right","D_left","D_right",
                          "R_left_to_right","T_left_to_right","units"}
  4. Middlebury text   : calib.txt with cam0=[...] cam1=[...] doffs= baseline= width= height=
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

_UNIT_TO_MM = {
    "mm": 1.0, "millimeter": 1.0, "millimeters": 1.0, "millimetre": 1.0, "millimetres": 1.0,
    "cm": 10.0, "centimeter": 10.0, "centimeters": 10.0, "centimetre": 10.0, "centimetres": 10.0,
    "m": 1000.0, "meter": 1000.0, "meters": 1000.0, "metre": 1000.0, "metres": 1000.0,
    "in": 25.4, "inch": 25.4, "inches": 25.4,
}


class CalibrationFormatError(ValueError):
    """Raised for malformed calibration content or an ambiguous unit."""


def unit_factor_to_mm(units: Optional[str]) -> Optional[float]:
    """Millimetres per one declared unit; None when no unit was declared."""
    if units is None:
        return None
    key = str(units).strip().lower()
    if key not in _UNIT_TO_MM:
        raise CalibrationFormatError(
            f"Unknown calibration units '{units}'. Use one of: millimeters, centimeters, meters, inches."
        )
    return _UNIT_TO_MM[key]


def parse_middlebury_text(text: str) -> Dict[str, Any]:
    """Parses a Middlebury ``calib.txt`` into the K-matrix rectified JSON form (millimetres)."""
    fields: Dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key.strip()] = value.strip()

    def matrix(name: str):
        raw = fields.get(name)
        if not raw:
            raise CalibrationFormatError(f"Middlebury calibration is missing '{name}'.")
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw)]
        if len(nums) != 9:
            raise CalibrationFormatError(f"'{name}' must contain 9 numbers, found {len(nums)}.")
        return [nums[0:3], nums[3:6], nums[6:9]]

    out: Dict[str, Any] = {
        "mode": "rectified",
        "K_left": matrix("cam0"),
        "K_right": matrix("cam1"),
        "units": "millimeters",  # Middlebury baseline is documented in millimetres
    }
    try:
        out["baseline"] = float(fields["baseline"])
        out["doffs"] = float(fields.get("doffs", 0.0))
        if "width" in fields and "height" in fields:
            out["image_size"] = [int(float(fields["width"])), int(float(fields["height"]))]
        if "ndisp" in fields:
            out["disparity_range"] = [0.0, float(fields["ndisp"])]
    except (KeyError, ValueError) as exc:
        raise CalibrationFormatError(f"Middlebury calibration is incomplete: {exc}") from exc
    return out


def _check_matrix(name: str, m: Any, shape: Tuple[int, int] = (3, 3)):
    try:
        ok = len(m) == shape[0] and all(len(r) == shape[1] for r in m)
        [[float(v) for v in r] for r in m]
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise CalibrationFormatError(f"'{name}' must be a {shape[0]}x{shape[1]} numeric matrix.")


def normalize_calibration_dict(data: Dict[str, Any]) -> Tuple[Dict[str, Any], str, list]:
    """
    Returns ``(native_dict, source_format, notes)``. ``native_dict`` always uses millimetres.
    Dicts already in native form pass through unchanged (source_format == "native").
    """
    notes: list = []
    data = dict(data)

    # --- K-matrix raw stereo rig -------------------------------------------------------
    if data.get("mode") == "stereo" or "R_left_to_right" in data or "T_left_to_right" in data:
        for k in ("K_left", "K_right", "R_left_to_right"):
            if k not in data:
                raise CalibrationFormatError(f"Raw stereo calibration is missing '{k}'.")
        _check_matrix("K_left", data["K_left"])
        _check_matrix("K_right", data["K_right"])
        _check_matrix("R_left_to_right", data["R_left_to_right"])
        t = data.get("T_left_to_right")
        if not isinstance(t, (list, tuple)) or len(t) != 3:
            raise CalibrationFormatError("'T_left_to_right' must be [Tx, Ty, Tz].")
        factor = unit_factor_to_mm(data.get("units"))
        if factor is None:
            raise CalibrationFormatError(
                "Raw stereo calibration needs a 'units' field (e.g. \"meters\" or \"millimeters\") "
                "so the translation vector can be converted to millimetres."
            )
        size = data.get("image_size")
        native: Dict[str, Any] = {
            "mode": "full_stereo_rig",
            "K1": data["K_left"], "K2": data["K_right"],
            "D1": list(data.get("D_left") or [0, 0, 0, 0, 0]),
            "D2": list(data.get("D_right") or [0, 0, 0, 0, 0]),
            "R": data["R_left_to_right"],
            "T": [float(v) * factor for v in t],
        }
        if len(native["D1"]) < 4:
            native["D1"] = native["D1"] + [0.0] * (4 - len(native["D1"]))
        if len(native["D2"]) < 4:
            native["D2"] = native["D2"] + [0.0] * (4 - len(native["D2"]))
        if size and len(size) == 2:
            native["image_width"], native["image_height"] = int(size[0]), int(size[1])
        notes.append(f"Translation converted from '{data['units']}' to millimetres (x{factor:g}).")
        return native, "k_matrix_stereo", notes

    # --- K-matrix rectified ------------------------------------------------------------
    if "K_left" in data:
        _check_matrix("K_left", data["K_left"])
        if "baseline" not in data:
            raise CalibrationFormatError("Rectified calibration with 'K_left' also needs a positive 'baseline'.")
        factor = unit_factor_to_mm(data.get("units"))
        baseline = float(data["baseline"])
        if factor is None:
            if baseline < 2.0:
                raise CalibrationFormatError(
                    f"Baseline {baseline:g} has no 'units' and looks like metres. Add \"units\": \"meters\" "
                    "(or \"millimeters\") so the 3D scale is correct."
                )
            factor = 1.0
            notes.append("No 'units' given; baseline assumed to be in millimetres.")
        k = data["K_left"]
        native = {
            "mode": "rectified",
            "baseline_distance_mm": baseline * factor,
            "focal_length_px": float(k[0][0]),
            "focal_length_y_px": float(k[1][1]),
            "principal_point": [float(k[0][2]), float(k[1][2])],
            "doffs": float(data.get("doffs", 0.0)),
        }
        if "doffs" not in data and "K_right" in data:
            _check_matrix("K_right", data["K_right"])
            native["doffs"] = float(data["K_right"][0][2]) - float(k[0][2])
            notes.append("'doffs' derived from K_right.cx - K_left.cx.")
        size = data.get("image_size")
        if size and len(size) == 2:
            native["image_width"], native["image_height"] = int(size[0]), int(size[1])
        if data.get("disparity_range"):
            native["disparity_range"] = [float(v) for v in data["disparity_range"]]
        if factor != 1.0:
            notes.append(f"Baseline converted from '{data.get('units')}' to millimetres (x{factor:g}).")
        return native, "k_matrix_rectified", notes

    # --- Native: honour explicit 'units' if a unit-less alias such as 'baseline' is used --
    native_keys = ("baseline_distance_mm", "baseline_mm")
    if "units" in data and not any(k in data for k in native_keys) and "baseline" in data:
        factor = unit_factor_to_mm(data["units"]) or 1.0
        data["baseline_distance_mm"] = float(data.pop("baseline")) * factor
        notes.append(f"Baseline converted from '{data['units']}' to millimetres (x{factor:g}).")
        return data, "native", notes
    if "baseline" in data and not any(k in data for k in native_keys):
        baseline = float(data["baseline"]) if isinstance(data["baseline"], (int, float)) else None
        if baseline is not None and baseline < 2.0:
            raise CalibrationFormatError(
                f"'baseline' {baseline:g} has no 'units' and looks like metres. Use 'baseline_distance_mm' "
                "or add \"units\": \"meters\"."
            )
    return data, "native", notes
