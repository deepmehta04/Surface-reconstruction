"""
Calibration sanity checks for full stereo rig calibrations.

A calibration is only valid for the camera positions, orientation and focus it was measured
with. If the cameras were moved or re-aimed afterwards, the stored rotation and translation no
longer describe the images and any 3D result would be silently wrong.

`check_calibration_consistency` measures how well the stored geometry explains the images:
matched features must lie on the epipolar lines the calibration predicts. Typical values:
about 1 to 4 px for a matching calibration (real VIC-3D pairs), 20 px or more for a mismatching one.

Limits (measured on a synthetic flat wall):
- Detected immediately: rotation errors about the X or Z axis (3 degrees gives 14 to 16 px) and a wrong
  baseline direction.
- NOT detectable: a wrong toe-in angle (rotation about Y; a 40 degree error gives only about 5 px) and a
  wrong baseline length (scale), because on a nearly flat scene they only move matches ALONG the epipolar
  lines. Absolute depth, tilt and scale therefore depend on the calibration being right for this setup.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def skew_matrix(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def fundamental_from_calibration(K0, K1, R, t) -> np.ndarray:
    """Fundamental matrix for X_cam1 = R * X_cam0 + t (pixel coordinates)."""
    return np.linalg.inv(K1).T @ skew_matrix(np.asarray(t, float)) @ np.asarray(R, float) @ np.linalg.inv(K0)


def sampson_distance(F: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """First-order geometric (Sampson) distance in pixels for each correspondence."""
    x0 = np.c_[p0, np.ones(len(p0))]
    x1 = np.c_[p1, np.ones(len(p1))]
    fx0 = x0 @ F.T
    ftx1 = x1 @ F
    num = np.abs(np.sum(x1 * fx0, axis=1))
    den = np.sqrt(fx0[:, 0] ** 2 + fx0[:, 1] ** 2 + ftx1[:, 0] ** 2 + ftx1[:, 1] ** 2)
    return num / np.maximum(den, 1e-12)


def sparse_feature_matches(
    gray0: np.ndarray, gray1: np.ndarray, n_features: int = 8000, ratio: float = 0.8
) -> Tuple[np.ndarray, np.ndarray]:
    """SIFT matches (robust to the large viewpoint change of a converging rig); ORB fallback."""
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(n_features, contrastThreshold=0.02)
        norm = cv2.NORM_L2
    else:  # pragma: no cover - very old OpenCV
        detector = cv2.ORB_create(n_features)
        norm = cv2.NORM_HAMMING
    k0, d0 = detector.detectAndCompute(gray0, None)
    k1, d1 = detector.detectAndCompute(gray1, None)
    empty = np.zeros((0, 2), np.float64)
    if d0 is None or d1 is None or len(k0) < 8 or len(k1) < 8:
        return empty, empty
    pairs = cv2.BFMatcher(norm).knnMatch(d0, d1, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if not good:
        return empty, empty
    p0 = np.float64([k0[m.queryIdx].pt for m in good])
    p1 = np.float64([k1[m.trainIdx].pt for m in good])
    return p0, p1


@dataclass
class CalibrationConsistency:
    median_error_px: Optional[float]
    n_inliers: int
    verdict: str                      # "pass" | "warn" | "fail" | "unknown"
    message: str

    def to_dict(self) -> Dict:
        return asdict(self)


def check_calibration_consistency(
    gray0: np.ndarray,
    gray1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    warn_px: float = 6.0,
    fail_px: float = 12.0,
    matches: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> CalibrationConsistency:
    """
    Compare the stored calibration with the images (both already undistorted, same K).
    Matches are first filtered with a model-free RANSAC fundamental matrix so only real
    correspondences are scored.
    """
    p0, p1 = matches if matches is not None else sparse_feature_matches(gray0, gray1)
    if len(p0) < 20:
        return CalibrationConsistency(None, int(len(p0)), "unknown",
                                      "Too few feature matches to verify the calibration (low texture or very different views).")
    _, mask = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, 1.5, 0.999, 10000)
    if mask is None:
        return CalibrationConsistency(None, 0, "unknown", "Could not verify the calibration (no consistent matches).")
    inl = mask.ravel().astype(bool)
    if inl.sum() < 15:
        return CalibrationConsistency(None, int(inl.sum()), "unknown", "Too few consistent matches to verify the calibration.")
    F = fundamental_from_calibration(K0, K1, R, t)
    err = float(np.median(sampson_distance(F, p0[inl], p1[inl])))
    n = int(inl.sum())
    if err > fail_px:
        return CalibrationConsistency(
            err, n, "fail",
            f"The calibration does not match these images: matched features are {err:.1f} px away from the epipolar "
            "lines it predicts (1 to 4 px is normal). The cameras were probably moved, re-aimed or refocused "
            "since calibration. Recalibrate for this setup or upload the calibration measured for these images.")
    if err > warn_px:
        return CalibrationConsistency(err, n, "warn",
                                      f"The calibration only roughly matches these images ({err:.1f} px epipolar error); "
                                      "measurements may be inaccurate.")
    return CalibrationConsistency(err, n, "pass", f"Calibration consistent with the images ({err:.2f} px epipolar error).")
