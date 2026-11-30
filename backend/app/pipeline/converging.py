"""
Metric 3D reconstruction for converging (toed-in) stereo rigs.

Why a separate method?
----------------------
The standard path rectifies the pair into two parallel cameras and matches along image rows.
For a rig whose cameras are rotated towards each other by a large angle (for example 55 degrees,
as in the VIC-3D setup of the professor's data) rectification zooms the images by roughly 5x and
produces disparities wider than the image, so the two views barely overlap and matching fails.

Method (plane sweep with exact triangulation)
---------------------------------------------
1. Match sparse features and keep those consistent with the calibrated epipolar geometry.
2. Triangulate them and fit the dominant surface plane (a wall) in camera-0 coordinates.
3. Use the calibration to build the homography induced by that plane and warp the right image
   into the left camera's view. Points on the plane now line up; only the surface relief and
   anything off the plane keeps a small residual parallax.
4. Match only that small residual with StereoSGBM (a short, data-driven search range).
5. Triangulate every match EXACTLY with the full calibration (K0, K1, R, t incl. skew),
   so the result is in millimetres and does not depend on the horizontal-row approximation.

Output is in the camera-0 frame: +X right, +Y down, +Z forward (millimetres).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .calibration_check import (
    fundamental_from_calibration,
    sampson_distance,
    sparse_feature_matches,
)
from .depth import PointCloudData


def rotation_angle_deg(R: np.ndarray) -> float:
    """Total rotation angle of a rotation matrix, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(R, float)) - 1.0) / 2.0, -1.0, 1.0))))


def is_converging(R: np.ndarray, threshold_deg: float = 15.0) -> bool:
    """True when the cameras are toed in strongly enough that parallel rectification is a poor model."""
    return rotation_angle_deg(R) > threshold_deg


def undistort_if_needed(img: np.ndarray, K: np.ndarray, D: List[float]) -> np.ndarray:
    """Remove lens distortion while keeping the same camera matrix. No-op for zero distortion."""
    if D is not None and np.any(np.abs(np.asarray(D, float)) > 1e-12):
        return cv2.undistort(img, K, np.asarray(D, float))
    return img


def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _normalize_local(gray: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """Local contrast normalisation: removes exposure, vignetting and flash differences between cameras."""
    g = gray.astype(np.float32)
    mu = cv2.GaussianBlur(g, (0, 0), sigma)
    sd = np.sqrt(cv2.GaussianBlur((g - mu) ** 2, (0, 0), sigma)) + 4.0
    return np.clip(128.0 + 45.0 * (g - mu) / sd, 0, 255).astype(np.uint8)


def _fit_plane(points: np.ndarray, thr: float, iters: int = 300, seed: int = 0) -> Tuple[np.ndarray, float, np.ndarray]:
    """Robust (RANSAC then least squares) plane n.X = d with n[2] > 0."""
    rng = np.random.default_rng(seed)
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
    for _ in range(iters):
        s = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        d = float(n @ s[0])
        inl = np.abs(points @ n - d) < thr
        if best is None or inl.sum() > best[0].sum():
            best = (inl, n, d)
    if best is None:
        raise ValueError("Could not fit a reference plane to the matched features.")
    inl = best[0]
    c = points[inl].mean(0)
    _, _, vt = np.linalg.svd(points[inl] - c, full_matrices=False)
    n = vt[2]
    if n[2] < 0:
        n = -n
    return n, float(n @ c), inl


def _triangulate(P0: np.ndarray, P1: np.ndarray, p0: np.ndarray, p1: np.ndarray, chunk: int = 250_000) -> np.ndarray:
    out = np.empty((len(p0), 3), np.float64)
    for i in range(0, len(p0), chunk):
        X = cv2.triangulatePoints(P0, P1, p0[i:i + chunk].T.astype(np.float64), p1[i:i + chunk].T.astype(np.float64))
        out[i:i + chunk] = (X[:3] / X[3]).T
    return out


@dataclass
class ConvergingResult:
    depth_mm: np.ndarray                 # HxW, Z in camera-0 frame, NaN where unknown
    xyz_mm: np.ndarray                   # HxW x 3, camera-0 frame, NaN where unknown
    left_gray: np.ndarray
    warped_right: np.ndarray             # right image warped into the left view (for inspection)
    plane_normal: np.ndarray
    plane_distance_mm: float
    sparse_inliers: int
    valid_fraction: float                # share of the overlapping image that received a depth
    search_range_px: Tuple[int, int]
    verdict: str                         # "pass" | "warn" | "fail"
    messages: List[str] = field(default_factory=list)

    def quality_dict(self) -> Dict:
        return {
            "mode": "converging_plane_sweep",
            "verdict": self.verdict,
            "messages": self.messages,
            "valid_fraction": round(self.valid_fraction, 3),
            "sparse_inliers": self.sparse_inliers,
            "plane_normal": [round(float(x), 4) for x in self.plane_normal],
            "plane_distance_mm": round(self.plane_distance_mm, 2),
            "residual_search_range_px": list(self.search_range_px),
        }


def reconstruct_converging(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    K0: np.ndarray,
    D0: List[float],
    K1: np.ndarray,
    D1: List[float],
    R: np.ndarray,
    t: np.ndarray,
    scale: Optional[float] = None,
    min_intensity: int = 30,
    block_size: int = 9,
    uniqueness: int = 2,
    max_diff: int = 3,
    speckle_window: int = 120,
    max_search_span_px: int = 320,
) -> ConvergingResult:
    """
    Reconstruct a metric depth map in the left (camera 0) view of a converging stereo rig.

    Raises ValueError with a plain-language message when the pair cannot be reconstructed.
    """
    K0, K1 = np.asarray(K0, float), np.asarray(K1, float)
    R, t = np.asarray(R, float), np.asarray(t, float).reshape(3)

    left = undistort_if_needed(left_bgr, K0, D0)
    right = undistort_if_needed(right_bgr, K1, D1)
    g0, g1 = _to_gray(left), _to_gray(right)
    h, w = g0.shape
    if g1.shape != g0.shape:
        raise ValueError("Left and right images must have the same size.")

    P0 = K0 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K1 @ np.hstack([R, t[:, None]])
    F = fundamental_from_calibration(K0, K1, R, t)

    # 1. sparse matches consistent with the calibration
    p0, p1 = sparse_feature_matches(g0, g1)
    if len(p0) >= 8:
        keep = sampson_distance(F, p0, p1) < 4.0
        p0, p1 = p0[keep], p1[keep]
    if len(p0) < 12:
        raise ValueError(
            f"Only {len(p0)} feature matches agree with the calibration. Either the surface has too little texture, "
            "or the calibration does not match these images.")

    # 2. triangulate, fit the dominant plane
    X = _triangulate(P0, P1, p0, p1)
    z1 = (R @ X.T + t[:, None]).T[:, 2]
    front = (X[:, 2] > 0) & (z1 > 0)
    X, p0, p1 = X[front], p0[front], p1[front]
    if len(X) < 10:
        raise ValueError("Matched features do not triangulate in front of both cameras; check left/right order and calibration.")
    z_med = float(np.median(X[:, 2]))
    plausible = (X[:, 2] > 0.2 * z_med) & (X[:, 2] < 5.0 * z_med)
    X, p0, p1 = X[plausible], p0[plausible], p1[plausible]
    if len(X) < 10:
        raise ValueError("Matched features give inconsistent depths; the pair or calibration looks wrong.")
    normal, plane_d, _ = _fit_plane(X, thr=max(0.5, 0.0125 * z_med))

    # 3. plane-induced homography camera0 -> camera1, warp right image into the left view
    H = K1 @ (R + np.outer(t, normal) / plane_d) @ np.linalg.inv(K0)
    warped = cv2.warpPerspective(g1, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h),
                                 flags=cv2.WARP_INVERSE_MAP) > 200

    # 4. data-driven residual search range from the sparse matches
    pw = cv2.perspectiveTransform(p1[None], np.linalg.inv(H))[0]
    res_x = p0[:, 0] - pw[:, 0]
    lo_v, hi_v = np.percentile(res_x, [2, 98])
    margin = 12.0 + 0.2 * (hi_v - lo_v)
    lo, hi = int(np.floor(lo_v - margin)), int(np.ceil(hi_v + margin))
    messages: List[str] = []
    if hi - lo > max_search_span_px:
        mid = (hi + lo) // 2
        lo, hi = mid - max_search_span_px // 2, mid + max_search_span_px // 2
        messages.append("The surface relief is very large for plane-based matching; part of it may be missing.")
    if scale is None:
        scale = 0.5 if w > 1400 else 1.0

    n0, n1 = _normalize_local(g0), _normalize_local(warped)
    if scale != 1.0:
        n0 = cv2.resize(n0, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        n1 = cv2.resize(n1, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lo_s = int(np.floor(lo * scale))
    num_s = int(np.ceil(max(hi - lo, 16) * scale / 16.0) * 16)
    num_s = max(16, min(num_s, ((n0.shape[1] - 16) // 16) * 16))
    sgbm = cv2.StereoSGBM_create(
        minDisparity=lo_s, numDisparities=num_s, blockSize=block_size,
        P1=8 * block_size * block_size, P2=32 * block_size * block_size,
        disp12MaxDiff=max_diff, uniquenessRatio=uniqueness,
        speckleWindowSize=speckle_window, speckleRange=2, preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    raw = sgbm.compute(n0, n1)
    valid_small = raw > (lo_s - 1) * 16
    disp = np.where(valid_small, raw.astype(np.float32) / 16.0, np.nan).astype(np.float32)
    del raw
    if scale != 1.0:
        disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_NEAREST) / scale

    # 5. exact triangulation of every match
    overlap = inside & (g0 > min_intensity)
    ok = np.isfinite(disp) & overlap
    v, u = np.nonzero(ok)
    d = disp[v, u].astype(np.float64)
    xw = np.stack([u - d, v.astype(np.float64)], axis=1)           # match in the warped right image
    p1_dense = cv2.perspectiveTransform(xw[None], H)[0]            # ... in the original right image
    p0_dense = np.stack([u, v], axis=1).astype(np.float64)
    Xd = _triangulate(P0, P1, p0_dense, p1_dense)
    good = (Xd[:, 2] > 0.2 * z_med) & (Xd[:, 2] < 5.0 * z_med)

    depth = np.full((h, w), np.nan, np.float32)
    xyz = np.full((h, w, 3), np.nan, np.float32)
    depth[v[good], u[good]] = Xd[good, 2]
    xyz[v[good], u[good]] = Xd[good]

    n_overlap = max(int(overlap.sum()), 1)
    valid_fraction = float(good.sum()) / n_overlap
    verdict = "pass"
    if valid_fraction < 0.08:
        verdict = "fail"
        messages.append(f"Only {valid_fraction:.0%} of the overlapping image produced a depth. The surface probably has too "
                        "little texture, or lighting differs too much between the two cameras.")
    elif valid_fraction < 0.25:
        verdict = "warn"
        messages.append(f"Only {valid_fraction:.0%} of the overlapping image produced a depth; the model will have gaps.")

    return ConvergingResult(
        depth_mm=depth, xyz_mm=xyz, left_gray=g0, warped_right=warped,
        plane_normal=normal, plane_distance_mm=plane_d, sparse_inliers=int(len(X)),
        valid_fraction=valid_fraction, search_range_px=(lo, hi), verdict=verdict, messages=messages,
    )


def to_point_cloud_data(result: ConvergingResult, left_bgr: np.ndarray) -> PointCloudData:
    """Convert to the viewer frame used by the app: (X, -Y, -Z), RGB colours from the left image."""
    m = np.isfinite(result.depth_mm)
    P = result.xyz_mm[m].astype(np.float32)
    if len(P) == 0:
        raise ValueError("No valid 3D points were reconstructed.")
    bgr = left_bgr if left_bgr.ndim == 3 else cv2.cvtColor(left_bgr, cv2.COLOR_GRAY2BGR)
    colors = bgr[m][:, [2, 1, 0]].astype(np.uint8)
    pts = np.stack([P[:, 0], -P[:, 1], -P[:, 2]], axis=1)
    z = P[:, 2]
    return PointCloudData(points=pts, colors=colors, valid_count=int(len(P)),
                          depth_min_mm=float(z.min()), depth_max_mm=float(z.max()), depth_median_mm=float(np.median(z)))


def depth_visualization(depth_mm: np.ndarray) -> np.ndarray:
    """TURBO colour image of the depth map; unknown pixels dark gray."""
    m = np.isfinite(depth_mm)
    vis = np.full((*depth_mm.shape, 3), 30, np.uint8)
    if m.any():
        lo, hi = np.percentile(depth_mm[m], [2, 98])
        if hi > lo:
            norm = np.clip((depth_mm - lo) / (hi - lo) * 255.0, 0, 255)
            norm = np.nan_to_num(norm).astype(np.uint8)
            vis[m] = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)[m]
    return vis
