"""
Calibration parser and contract validator for Surface stereo reconstruction.

Enforces strict physical constraints:
- Case A: Already-rectified stereo parameters (requires baseline_distance_mm > 0 and focal_length_px > 0).
- Case B: Raw stereo rig parameters (requires K1, K2, D1, D2, R, T).

Rejects incomplete or ambiguous calibration with detailed human-readable error messages.
"""

import json
from typing import Dict, Any, Union, Tuple
from pydantic import ValidationError
from ..models.calibration import (
    RectifiedStereoCalibration,
    FullStereoRigCalibration,
    StereoCalibration,
    CalibrationSummary,
)


class CalibrationValidationError(ValueError):
    """Raised when a calibration payload fails geometric validation or is insufficient."""
    pass



def _rotation_from_euler(angles_deg, convention: str):
    """Rotation matrix from three Euler angles (degrees) about X, Y, Z."""
    import numpy as np

    rx, ry, rz = (np.radians(float(a)) for a in angles_deg)
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    conv = (convention or "extrinsic_xyz").lower()
    if conv in ("extrinsic_xyz", "rz_ry_rx", "vic3d"):
        return Rz @ Ry @ Rx          # rotate about fixed X, then Y, then Z (verified on the VIC-3D data)
    if conv in ("intrinsic_xyz", "rx_ry_rz"):
        return Rx @ Ry @ Rz
    raise CalibrationValidationError(
        f"Unsupported rotation_convention '{convention}'. Use 'extrinsic_xyz' (R = Rz*Ry*Rx) or 'intrinsic_xyz' (R = Rx*Ry*Rz)."
    )


def _normalize_alternate_formats(data: dict, image_width=None, image_height=None) -> dict:
    """
    Accepts the 'stereo' template format used by this project's calibration template and by
    StereoImage_to_pointCloud/reconstruct.py:
        K_left, K_right, D_left, D_right, T_left_to_right (+ R_left_to_right OR rotation_euler_degrees_xyz),
        image_size, units
    and converts it to the full stereo rig keys the rest of the backend uses. Returns the input unchanged when it
    is not in that format.
    """
    if "K_left" not in data or "K_right" not in data:
        return data
    if any(k in data for k in ("left_camera_matrix", "K1", "rotation_matrix", "R")):
        return data                                         # already in a supported format

    import numpy as np

    def need(key):
        if key not in data:
            raise CalibrationValidationError(f"Calibration is missing '{key}'.")
        return data[key]

    if "T_left_to_right" not in data:
        raise CalibrationValidationError("Calibration is missing 'T_left_to_right' (translation from the left to the right camera).")
    if "R_left_to_right" in data:
        R = np.array(data["R_left_to_right"], float)
    elif "rotation_euler_degrees_xyz" in data:
        angles = data["rotation_euler_degrees_xyz"]
        if not isinstance(angles, (list, tuple)) or len(angles) != 3:
            raise CalibrationValidationError("'rotation_euler_degrees_xyz' must contain exactly three angles (RX, RY, RZ in degrees).")
        R = _rotation_from_euler(angles, data.get("rotation_convention", "extrinsic_xyz"))
    else:
        raise CalibrationValidationError("Calibration needs 'R_left_to_right' (3x3) or 'rotation_euler_degrees_xyz' (RX, RY, RZ).")
    if R.shape != (3, 3):
        raise CalibrationValidationError("'R_left_to_right' must be a 3x3 matrix.")

    T = np.array(data["T_left_to_right"], float).reshape(-1)
    if T.shape != (3,):
        raise CalibrationValidationError("'T_left_to_right' must contain exactly three numbers (TX, TY, TZ).")
    units = str(data.get("units", "millimeters")).lower()
    scale = {"millimeters": 1.0, "millimetres": 1.0, "mm": 1.0, "centimeters": 10.0, "centimetres": 10.0, "cm": 10.0,
             "meters": 1000.0, "metres": 1000.0, "m": 1000.0}.get(units)
    if scale is None:
        raise CalibrationValidationError(f"Unsupported units '{data.get('units')}'. Use millimeters, centimeters or meters.")
    T = T * scale

    def dist(key):
        d = data.get(key)
        return [0.0, 0.0, 0.0, 0.0, 0.0] if not d else [float(x) for x in d]

    size = data.get("image_size") or [image_width, image_height]
    if not size or size[0] is None or size[1] is None:
        raise CalibrationValidationError("Calibration is missing 'image_size' ([width, height]).")
    return {
        "mode": "full_stereo_rig",
        "image_width": int(size[0]),
        "image_height": int(size[1]),
        "K1": need("K_left"),
        "K2": need("K_right"),
        "D1": dist("D_left"),
        "D2": dist("D_right"),
        "R": R.tolist(),
        "T": T.tolist(),
    }


def parse_calibration(
    raw_content: Union[str, bytes, dict],
    file_name: str = "camera_calibration.json",
    image_width: int = None,
    image_height: int = None,
) -> Tuple[StereoCalibration, CalibrationSummary]:
    """
    Parses and strictly validates camera calibration data.

    Returns:
        Tuple of (StereoCalibration, CalibrationSummary)

    Raises:
        CalibrationValidationError: If JSON is invalid or calibration lacks required fields.
    """
    if isinstance(raw_content, (str, bytes)):
        try:
            data = json.loads(raw_content)
        except json.JSONDecodeError as e:
            raise CalibrationValidationError(
                f"Invalid calibration JSON: File '{file_name}' cannot be parsed as valid JSON. Details: {e.msg}"
            )
    elif isinstance(raw_content, dict):
        data = raw_content
    else:
        raise CalibrationValidationError(
            f"Unsupported calibration input type: {type(raw_content).__name__}"
        )

    if not isinstance(data, dict):
        raise CalibrationValidationError(
            f"Calibration JSON root must be an object/dictionary, got {type(data).__name__}."
        )

    data = _normalize_alternate_formats(data, image_width, image_height)

    # Detect whether input matches Case B (Raw Stereo Rig) or Case A (Rectified Stereo)
    has_rig_keys = any(
        k in data
        for k in (
            "left_camera_matrix",
            "K1",
            "camera_matrix_left",
            "rotation_matrix",
            "R",
            "translation_vector",
            "T",
        )
    )

    if has_rig_keys or data.get("mode") == "full_stereo_rig":
        # Case B: Full stereo rig calibration
        try:
            rig = FullStereoRigCalibration(**data)
            w = rig.image_width or image_width
            h = rig.image_height or image_height
            summary = CalibrationSummary(
                file_name=file_name,
                mode="full_stereo_rig",
                baseline_distance_mm=float(
                    (rig.translation_vector[0]**2 + rig.translation_vector[1]**2 + rig.translation_vector[2]**2)**0.5
                ),
                focal_length_px=float(rig.left_camera_matrix[0][0]),
                image_resolution=f"{w} × {h} px" if (w and h) else None,
                status="valid",
                notes="Full stereo rig calibration verified (K1, K2, D1, D2, R, T). Epipolar rectification enabled.",
            )
            return rig, summary
        except ValidationError as e:
            errors = [f"{err['loc']}: {err['msg']}" for err in e.errors()]
            raise CalibrationValidationError(
                f"Insufficient or invalid full stereo rig calibration: {'; '.join(errors)}. "
                "Raw unrectified stereo requires complete intrinsics (K1, K2), distortion (D1, D2), "
                "and relative pose (R, T)."
            )

    # Case A: Already-rectified stereo parameters
    has_rect_keys = any(
        k in data
        for k in (
            "baseline_distance_mm",
            "baseline",
            "baseline_mm",
            "focal_length_px",
            "focal_length",
            "focal_px",
            "fx",
        )
    )

    if has_rect_keys or data.get("mode") == "rectified" or "camera_model" in data:
        try:
            rect = RectifiedStereoCalibration(**data)
            # If principal point is omitted, set default based on resolution if provided
            if rect.principal_point is None and image_width and image_height:
                rect.principal_point = (image_width / 2.0, image_height / 2.0)

            w = rect.image_width or image_width
            h = rect.image_height or image_height
            summary = CalibrationSummary(
                file_name=file_name,
                mode="rectified",
                baseline_distance_mm=rect.baseline_distance_mm,
                focal_length_px=rect.focal_length_px,
                image_resolution=f"{w} × {h} px" if (w and h) else None,
                status="valid",
                notes="Rectified stereo calibration parameters verified (baseline distance and focal length).",
            )
            return rect, summary
        except ValidationError as e:
            errors = [f"{err['loc']}: {err['msg']}" for err in e.errors()]
            raise CalibrationValidationError(
                f"Insufficient calibration parameters: {'; '.join(errors)}. "
                "Rectified stereo reconstruction requires positive 'baseline_distance_mm' and 'focal_length_px'."
            )

    # If neither Case A nor Case B keys were found
    raise CalibrationValidationError(
        f"Insufficient calibration contract in '{file_name}': The file does not specify either "
        "(A) rectified stereo parameters ('baseline_distance_mm' and 'focal_length_px') or "
        "(B) full stereo rig parameters ('left_camera_matrix', 'right_camera_matrix', 'rotation_matrix', 'translation_vector'). "
        "A 3D surface cannot be accurately reconstructed without calibrated camera baseline and optical parameters."
    )
