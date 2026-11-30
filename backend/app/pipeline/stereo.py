"""
Classical stereo matching baseline using OpenCV StereoSGBM.

Computes sub-pixel horizontal disparity between epipolar-rectified left and right stereo images.
Outputs:
- Raw floating-point disparity map (disparity.npy)
- Color-mapped disparity visualization for quality assessment (disparity_vis.png)
"""

from typing import Tuple
import cv2
import numpy as np


def compute_stereo_sgbm(
    left_img: np.ndarray,
    right_img: np.ndarray,
    min_disparity: int = 0,
    num_disparities: int = 128,
    block_size: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes disparity using OpenCV Semi-Global Block Matching (StereoSGBM).

    Args:
        left_img: Rectified left BGR or grayscale image (H, W, 3) or (H, W).
        right_img: Rectified right BGR or grayscale image (H, W, 3) or (H, W).
        min_disparity: Minimum disparity search offset (typically 0).
        num_disparities: Disparity search range (must be divisible by 16).
        block_size: Matched block size (odd integer >= 3).

    Returns:
        Tuple of (disparity_float, disparity_vis):
        - disparity_float: np.float32 array of shape (H, W) in pixels.
        - disparity_vis: np.uint8 BGR image of shape (H, W, 3) with color-mapped valid disparities.
    """
    # Ensure num_disparities is divisible by 16
    if num_disparities % 16 != 0:
        num_disparities = ((num_disparities // 16) + 1) * 16

    # Convert to grayscale if necessary
    if len(left_img.shape) == 3:
        gray_left = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
    else:
        gray_left = left_img.copy()

    if len(right_img.shape) == 3:
        gray_right = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
    else:
        gray_right = right_img.copy()

    # Pre-filter / enhance contrast slightly for robust correlation
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_left = clahe.apply(gray_left)
    gray_right = clahe.apply(gray_right)

    # OpenCV SGBM configuration
    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * block_size * block_size,
        P2=32 * 3 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    # Compute raw 16-bit disparity (values scaled by 16)
    disp16 = sgbm.compute(gray_left, gray_right)

    # Convert to true sub-pixel floating-point disparity in pixel units
    disparity_float = disp16.astype(np.float32) / 16.0

    # Create visualization
    valid_mask = (disparity_float > 0.5) & (disparity_float < (min_disparity + num_disparities)) & np.isfinite(disparity_float)

    disparity_vis = np.zeros((*disparity_float.shape, 3), dtype=np.uint8)

    if np.any(valid_mask):
        valid_vals = disparity_float[valid_mask]
        d_min = float(np.percentile(valid_vals, 2))
        d_max = float(np.percentile(valid_vals, 98))
        if d_max > d_min:
            norm_disp = np.clip((disparity_float - d_min) / (d_max - d_min) * 255.0, 0, 255).astype(np.uint8)
        else:
            norm_disp = np.zeros_like(disparity_float, dtype=np.uint8)

        # Apply TURBO colormap (high perceptual contrast)
        colored = cv2.applyColorMap(norm_disp, cv2.COLORMAP_TURBO)
        disparity_vis[valid_mask] = colored[valid_mask]
        # Invalid pixels remain dark slate gray (30, 30, 30) for clarity
        disparity_vis[~valid_mask] = [30, 30, 30]

    return disparity_float, disparity_vis


# ---------------------------------------------------------------------------
# Adaptive version: chooses a correct disparity search range for every pair
# ---------------------------------------------------------------------------

from dataclasses import dataclass
from typing import Optional

from .stereo_quality import (
    DisparityRange,
    FeatureMatches,
    coherence_mask,
    estimate_disparity_range,
    match_features,
)


@dataclass
class AdaptiveStereoInfo:
    """What the adaptive matcher decided (saved with the job for transparency)."""
    min_disparity: int            # in working-resolution pixels
    num_disparities: int          # in working-resolution pixels
    scale: float                  # working resolution / original resolution
    range_source: str             # "matches" | "calibration" | "default"
    n_matches: int
    disparity_range_full_res: DisparityRange   # range in ORIGINAL pixel units
    matches: FeatureMatches


def colorize_disparity(disparity: np.ndarray) -> np.ndarray:
    """TURBO colour map of valid disparities; invalid pixels dark gray (same look as before)."""
    valid = np.isfinite(disparity) & (disparity > 0.5)
    vis = np.zeros((*disparity.shape, 3), dtype=np.uint8)
    vis[:] = (30, 30, 30)
    if np.any(valid):
        lo, hi = np.percentile(disparity[valid], [2, 98])
        if hi > lo:
            norm = np.clip((disparity - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
            vis[valid] = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)[valid]
    return vis


def compute_stereo_sgbm_adaptive(
    left_img: np.ndarray,
    right_img: np.ndarray,
    fx_px: Optional[float] = None,
    baseline_mm: Optional[float] = None,
    min_depth_mm: float = 300.0,
    max_depth_mm: float = 50000.0,
    max_working_width: int = 1920,
    block_size: int = 5,
    use_clahe: bool = False,
    reject_incoherent: bool = True,
) -> Tuple[np.ndarray, np.ndarray, AdaptiveStereoInfo]:
    """
    StereoSGBM with a search range chosen for THIS pair.

    Fixes the old behaviour where a fixed 0..128 px range silently produced wrong depth for
    close-range photographs (disparity > 128 px). Steps:
      1. match features and read the real disparity range off the data (fallback: calibration);
      2. downscale very large images so matching stays fast, then map disparity back;
      3. run SGBM only over the needed range [min, max];
      4. optionally drop disparities that disagree with their neighbours (random matches).

    Returns (disparity_float, disparity_vis, info). Invalid pixels are -1.0.
    """
    h, w = left_img.shape[:2]
    matches = match_features(left_img, right_img)
    full_range = estimate_disparity_range(
        matches, w, fx_px=fx_px, baseline_mm=baseline_mm,
        min_depth_mm=min_depth_mm, max_depth_mm=max_depth_mm,
    )

    gl = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY) if left_img.ndim == 3 else left_img.copy()
    gr = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY) if right_img.ndim == 3 else right_img.copy()

    scale = min(1.0, max_working_width / float(w))
    if scale < 1.0:
        size = (int(round(w * scale)), int(round(h * scale)))
        gl = cv2.resize(gl, size, interpolation=cv2.INTER_AREA)
        gr = cv2.resize(gr, size, interpolation=cv2.INTER_AREA)
    ww = gl.shape[1]

    if use_clahe:   # off by default: CLAHE amplifies sensor noise on smooth concrete
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gl, gr = clahe.apply(gl), clahe.apply(gr)

    min_d = int(np.floor(full_range.min_disparity * scale))
    max_d = int(np.ceil(full_range.max_disparity * scale))
    num_d = int(np.ceil(max(max_d - min_d, 16) / 16.0) * 16)
    # SGBM needs the image to be wider than its search range
    num_d = int(min(num_d, ((ww - min_d - 16) // 16) * 16))
    if num_d < 16:
        raise ValueError(
            "The estimated disparity range is wider than the image. The cameras are too close to the "
            "surface for this baseline; increase the distance or reduce the baseline."
        )

    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_d,
        numDisparities=num_d,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    raw = sgbm.compute(gl, gr)
    # OpenCV marks invalid pixels with (minDisparity - 1) * 16
    valid_small = raw > (min_d - 1) * 16
    disp_small = np.where(valid_small, raw.astype(np.float32) / 16.0, -1.0).astype(np.float32)

    if scale < 1.0:
        num = cv2.resize(np.where(valid_small, disp_small, 0.0).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        den = cv2.resize(valid_small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        disparity = np.where(den > 0.5, num / np.maximum(den, 1e-6) / scale, -1.0).astype(np.float32)
    else:
        disparity = disp_small

    if reject_incoherent:
        keep = coherence_mask(disparity)
        disparity = np.where(keep, disparity, -1.0).astype(np.float32)

    info = AdaptiveStereoInfo(
        min_disparity=min_d,
        num_disparities=num_d,
        scale=scale,
        range_source=full_range.source,
        n_matches=full_range.n_matches,
        disparity_range_full_res=full_range,
        matches=matches,
    )
    return disparity, colorize_disparity(disparity), info
