"""
Stereo pair quality checks and data-driven disparity range estimation.

Why this module exists
----------------------
Classical stereo matching (OpenCV StereoSGBM) fails *silently* in three common situations
for close-up crack photographs:

1. The true disparity is larger than the search range, so every match is wrong.
2. The surface has very little texture (smooth concrete), so matches are random.
3. The pair is not properly rectified (vertical offset between left and right).

All three produce numbers that look valid but are wrong. The helpers below measure the pair
BEFORE matching (to choose a correct search range and warn about misalignment) and the
disparity map AFTER matching (to reject incoherent results), so the pipeline can fail with a
clear message instead of producing a wrong 3D model.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Feature matching shared by the range estimator and the rectification check
# ---------------------------------------------------------------------------

@dataclass
class FeatureMatches:
    """Matched ORB keypoints between left and right image (pixel coordinates)."""
    xl: np.ndarray
    yl: np.ndarray
    xr: np.ndarray
    yr: np.ndarray

    @property
    def count(self) -> int:
        return int(self.xl.shape[0])


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def match_features(
    left: np.ndarray,
    right: np.ndarray,
    max_width: int = 1600,
    n_features: int = 4000,
) -> FeatureMatches:
    """
    Match ORB features between the two images and return coordinates in ORIGINAL pixel units.
    Uses a ratio test and keeps only mutual-consistent, geometrically plausible matches.
    """
    gl, gr = _to_gray(left), _to_gray(right)
    h, w = gl.shape[:2]
    scale = min(1.0, max_width / float(w))
    if scale < 1.0:
        size = (int(round(w * scale)), int(round(h * scale)))
        gl = cv2.resize(gl, size, interpolation=cv2.INTER_AREA)
        gr = cv2.resize(gr, size, interpolation=cv2.INTER_AREA)

    orb = cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
    kl, dl = orb.detectAndCompute(gl, None)
    kr, dr = orb.detectAndCompute(gr, None)
    empty = FeatureMatches(*(np.zeros(0, np.float32) for _ in range(4)))
    if dl is None or dr is None or len(kl) < 8 or len(kr) < 8:
        return empty

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = matcher.knnMatch(dl, dr, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.8 * n.distance]
    if not good:
        return empty

    xl = np.array([kl[m.queryIdx].pt[0] for m in good], np.float32) / scale
    yl = np.array([kl[m.queryIdx].pt[1] for m in good], np.float32) / scale
    xr = np.array([kr[m.trainIdx].pt[0] for m in good], np.float32) / scale
    yr = np.array([kr[m.trainIdx].pt[1] for m in good], np.float32) / scale
    return FeatureMatches(xl, yl, xr, yr)


# ---------------------------------------------------------------------------
# Disparity range estimation
# ---------------------------------------------------------------------------

@dataclass
class DisparityRange:
    min_disparity: int
    max_disparity: int
    source: str          # "matches" | "calibration" | "default"
    n_matches: int = 0


def estimate_disparity_range(
    matches: FeatureMatches,
    image_width: int,
    fx_px: Optional[float] = None,
    baseline_mm: Optional[float] = None,
    min_depth_mm: float = 300.0,
    max_depth_mm: float = 50000.0,
) -> DisparityRange:
    """
    Choose the SGBM search range [min, max] in pixels.

    Preferred: robust percentiles of the horizontal shifts of matched features (data driven,
    works for any camera distance). Fallback: physics, d = f * B / Z, from the calibration.
    Last resort: the old fixed range 0..128.
    """
    if matches.count >= 30:
        dx = matches.xl - matches.xr                      # disparity of each matched feature
        dy = matches.yl - matches.yr
        ok = np.abs(dy - np.median(dy)) < 5.0             # drop obviously wrong matches
        dx = dx[ok]
        dx = dx[(dx > 0) & (dx < image_width * 0.8)]
        if dx.size >= 30:
            lo, hi = np.percentile(dx, [2, 98])
            margin = 12.0 + 0.15 * (hi - lo)
            min_d = int(max(0, np.floor(lo - margin)))
            max_d = int(np.ceil(hi + margin))
            # Far background has disparity near 0 and gives no usable feature matches (dx > 0 filter), so a
            # low lower bound is not trustworthy: include 0, otherwise background pixels get random matches
            # inside a range that does not contain their true disparity.
            if min_d < 0.3 * max_d:
                min_d = 0
            return DisparityRange(
                min_disparity=min_d,
                max_disparity=max_d,
                source="matches",
                n_matches=int(dx.size),
            )

    if fx_px and baseline_mm and fx_px > 0 and baseline_mm > 0:
        d_hi = fx_px * baseline_mm / max(min_depth_mm, 1.0)
        d_lo = fx_px * baseline_mm / max(max_depth_mm, 1.0)
        return DisparityRange(
            min_disparity=int(max(0, np.floor(d_lo * 0.8))),
            max_disparity=int(min(np.ceil(d_hi * 1.1) + 16, image_width * 0.5)),
            source="calibration",
            n_matches=matches.count,
        )

    return DisparityRange(0, 128, "default", matches.count)


# ---------------------------------------------------------------------------
# Rectification check
# ---------------------------------------------------------------------------

def estimate_vertical_misalignment(matches: FeatureMatches, image_width: int) -> Optional[float]:
    """
    Worst-case vertical offset (pixels) between left and right image across the image width.

    For a rectified pair matched points share the same row, so dy should be ~0 everywhere.
    We fit dy = a + b*x robustly (handles a constant shift and a small rotation).
    Returns None when there are too few matches to judge.
    """
    if matches.count < 25:
        return None
    x = matches.xl.astype(np.float64)
    dy = (matches.yl - matches.yr).astype(np.float64)
    # robust line fit: iterate, dropping gross outliers
    a, b = float(np.median(dy)), 0.0
    keep = np.ones_like(dy, dtype=bool)
    for _ in range(4):
        resid = dy - (a + b * x)
        sigma = 1.4826 * np.median(np.abs(resid[keep] - np.median(resid[keep]))) + 0.25
        keep = np.abs(resid) < 3.0 * sigma
        if keep.sum() < 15:
            break
        b, a = np.polyfit(x[keep], dy[keep], 1)
    return float(max(abs(a), abs(a + b * image_width)))


# ---------------------------------------------------------------------------
# Image texture and disparity coherence
# ---------------------------------------------------------------------------

def texture_fraction(img: np.ndarray, window: int = 9, min_std: float = 3.0) -> float:
    """
    Share of pixels with enough REAL local contrast for stereo matching (0..1).
    The image is slightly blurred first so independent sensor noise does not count as texture.
    """
    g = cv2.GaussianBlur(_to_gray(img).astype(np.float32), (0, 0), 1.2)
    mean = cv2.boxFilter(g, -1, (window, window))
    mean_sq = cv2.boxFilter(g * g, -1, (window, window))
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    return float(np.mean(std >= min_std))


def coherence_mask(disparity: np.ndarray, tol: float = 1.5) -> np.ndarray:
    """
    True where a valid disparity agrees with the median of its 5x5 neighbourhood.
    Random (wrong) matches in textureless areas disagree with their neighbours and are rejected;
    genuine surfaces, including gentle dents and bulges, are locally smooth and are kept.
    """
    d = disparity.astype(np.float32)
    valid = np.isfinite(d) & (d > 0.5)
    filled = np.where(valid, d, 0.0).astype(np.float32)
    med = cv2.medianBlur(filled, 5)
    nb = cv2.boxFilter(valid.astype(np.float32), -1, (5, 5))
    return valid & (nb >= 0.5) & (np.abs(d - med) <= tol)


# ---------------------------------------------------------------------------
# Overall assessment
# ---------------------------------------------------------------------------

@dataclass
class StereoQuality:
    valid_fraction: float
    coherent_fraction: float
    texture_fraction: float
    vertical_misalignment_px: Optional[float]
    verdict: str = "pass"                       # "pass" | "warn" | "fail"
    messages: List[str] = field(default_factory=list)
    disparity_range: Optional[Tuple[int, int]] = None
    range_source: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


def assess_stereo_quality(
    left: np.ndarray,
    disparity: np.ndarray,
    vertical_misalignment_px: Optional[float],
    disparity_range: Optional[DisparityRange] = None,
    min_valid_fraction: float = 0.15,
    min_coherent_fraction: float = 0.40,
) -> StereoQuality:
    """
    Judge a finished disparity map. Fractions are measured only on the image region where
    stereo matching is geometrically possible (right of the largest expected disparity).
    """
    h, w = disparity.shape[:2]
    x0 = 0
    if disparity_range is not None:
        x0 = int(min(disparity_range.max_disparity, 0.6 * w))
    region = np.zeros((h, w), bool)
    region[:, x0:] = True

    valid = np.isfinite(disparity) & (disparity > 0.5)
    coherent = coherence_mask(disparity)
    n_region = max(int(region.sum()), 1)
    valid_fraction = float((valid & region).sum()) / n_region
    n_valid = max(int((valid & region).sum()), 1)
    coherent_fraction = float((coherent & region).sum()) / n_valid
    tex = texture_fraction(left)

    q = StereoQuality(
        valid_fraction=round(valid_fraction, 3),
        coherent_fraction=round(coherent_fraction, 3),
        texture_fraction=round(tex, 3),
        vertical_misalignment_px=None if vertical_misalignment_px is None else round(vertical_misalignment_px, 2),
        disparity_range=None if disparity_range is None else (disparity_range.min_disparity, disparity_range.max_disparity),
        range_source=None if disparity_range is None else disparity_range.source,
    )

    fail, warn = [], []
    if vertical_misalignment_px is not None:
        if vertical_misalignment_px > 4.0:
            fail.append(f"Left and right images are misaligned vertically by about {vertical_misalignment_px:.1f} px. "
                        "The pair is not rectified; provide full stereo calibration or recapture with level cameras.")
        elif vertical_misalignment_px > 1.5:
            warn.append(f"Vertical misalignment of about {vertical_misalignment_px:.1f} px between the images; accuracy will suffer.")
    if valid_fraction < min_valid_fraction:
        fail.append(f"Only {valid_fraction:.0%} of the overlapping image produced a disparity. "
                    "The surface probably has too little texture or the cameras are too close to it.")
    elif valid_fraction < 0.40:
        warn.append(f"Only {valid_fraction:.0%} of the overlapping image produced a disparity.")
    if coherent_fraction < min_coherent_fraction:
        fail.append(f"Only {coherent_fraction:.0%} of the disparities are consistent with their neighbours, "
                    "which indicates random matching on a low-texture surface. Add texture (pattern/markers), improve lighting, or move closer.")
    elif coherent_fraction < 0.70:
        warn.append(f"Only {coherent_fraction:.0%} of the disparities are locally consistent; the 3D surface will be noisy.")
    if tex < 0.05:
        fail.append(f"The surface has almost no visible texture ({tex:.0%} of pixels have usable contrast), so stereo "
                    "matching cannot work. Add a speckle pattern or textured markers, improve lighting, or use a rougher area.")
    elif tex < 0.25:
        warn.append(f"Low surface texture ({tex:.0%} of pixels have usable contrast).")
    if disparity_range is not None and disparity_range.source != "matches":
        warn.append(f"Disparity range came from '{disparity_range.source}' (too few feature matches); results may be incomplete.")

    q.messages = fail + warn
    q.verdict = "fail" if fail else ("warn" if warn else "pass")
    return q
