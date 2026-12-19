"""
Stereo matchers (disparity estimation).

Two interchangeable back-ends share one function, ``compute_disparity``:

* ``sgbm`` - OpenCV Semi-Global Block Matching. Always available, CPU only, small.
* ``raft`` - Princeton RAFT-Stereo through the team's ``StereoImage_to_pointCloud``
  module. Much better on thin structures and weak texture, but needs PyTorch, a clone of
  the RAFT-Stereo repository and a checkpoint (see that module's README). It is OPTIONAL;
  ``matcher_status()`` tells the UI whether it can run on this node.

The protected module is imported, never edited.
"""

from __future__ import annotations

import importlib.util
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from .stereo import compute_stereo_sgbm

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RAFT_MODULE_DIR = _REPO_ROOT / "StereoImage_to_pointCloud"


# ---------------------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------------------
def raft_root() -> Path:
    return Path(os.environ.get("SURFACE_RAFT_ROOT") or (_RAFT_MODULE_DIR / "RAFT-Stereo"))


def raft_checkpoint() -> Path:
    env = os.environ.get("SURFACE_RAFT_CHECKPOINT")
    return Path(env) if env else raft_root() / "models" / "raftstereo-middlebury.pth"


def _torch_importable() -> bool:
    return importlib.util.find_spec("torch") is not None


def matcher_status() -> Dict[str, Dict[str, Any]]:
    """Reports which matchers can run on THIS node (never raises)."""
    status: Dict[str, Dict[str, Any]] = {
        "sgbm": {
            "available": True,
            "label": "OpenCV SGBM",
            "description": "Classical semi-global matching. Fast, CPU only, works everywhere.",
        }
    }
    reason: Optional[str] = None
    if not _torch_importable():
        reason = "PyTorch is not installed on this node. Fix: run `bash scripts/setup_ml.sh` (in the backend's virtual environment) and restart."
    elif not (raft_root() / "core" / "raft_stereo.py").is_file():
        reason = f"RAFT-Stereo source not found at {raft_root()}. Fix: run `bash scripts/setup_ml.sh`."
    elif not raft_checkpoint().is_file():
        reason = f"RAFT-Stereo weights not found at {raft_checkpoint()}. Fix: run `bash scripts/setup_ml.sh` (downloads them), then restart."
    status["raft"] = {
        "available": reason is None,
        "label": "RAFT-Stereo (deep learning)",
        "description": "Neural stereo matching. Higher quality, needs PyTorch + weights; best on a GPU.",
        "unavailable_reason": reason,
    }
    return status


# ---------------------------------------------------------------------------------------
# SGBM
# ---------------------------------------------------------------------------------------
def auto_num_disparities(width: int, max_disparity: Optional[int], disparity_range: Optional[Tuple[float, float]]) -> int:
    """Search range (multiple of 16). Explicit value > calibration hint > ~12% of image width."""
    if max_disparity:
        target = max_disparity
    elif disparity_range:
        target = int(np.ceil(disparity_range[1] * 1.1))
    else:
        target = max(128, int(0.12 * width))
    return int(min(512, max(32, ((target + 15) // 16) * 16)))


def _sgbm(left: np.ndarray, right: np.ndarray, max_disparity, disparity_range):
    nd = auto_num_disparities(left.shape[1], max_disparity, disparity_range)
    disp, vis = compute_stereo_sgbm(left, right, num_disparities=nd)
    return disp, vis, {"num_disparities": nd}


# ---------------------------------------------------------------------------------------
# RAFT-Stereo (lazy singleton)
# ---------------------------------------------------------------------------------------
_RAFT_LOCK = threading.Lock()
_RAFT_CACHE: Dict[str, Any] = {}


def _load_reconstruct_module():
    path = _RAFT_MODULE_DIR / "reconstruct.py"
    spec = importlib.util.spec_from_file_location("surface_raft_reconstruct", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raft(left_bgr: np.ndarray, right_bgr: np.ndarray, iterations: int, max_side: Optional[int]):
    st = matcher_status()["raft"]
    if not st["available"]:
        raise RuntimeError(f"RAFT-Stereo is unavailable: {st['unavailable_reason']}")
    import torch  # noqa: WPS433 (lazy on purpose)

    with _RAFT_LOCK:
        if "model" not in _RAFT_CACHE:
            module = _load_reconstruct_module()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model, padder = module.load_raft_model(
                raft_root=raft_root(),
                checkpoint=raft_checkpoint(),
                device=device,
                context_norm="batch",
                n_downsample=2,
                n_gru_layers=3,
                hidden_dims=[128, 128, 128],
                shared_backbone=False,
                slow_fast_gru=False,
                corr_implementation="alt",
            )
            _RAFT_CACHE.update(module=module, model=model, padder=padder, device=device)
        c = _RAFT_CACHE
        left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
        # CPU inference is slow/heavy, so cap the internal resolution there.
        side = max_side or max(left_bgr.shape[:2])
        if c["device"].type == "cpu":
            side = min(side, 800)
        disp = c["module"].predict_disparity(
            c["model"], c["padder"], left_rgb, right_rgb, side, int(iterations), c["device"]
        ).astype(np.float32)
    return disp, {"device": str(c["device"]), "iterations": int(iterations)}


# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------
def disparity_visualisation(disp: np.ndarray) -> np.ndarray:
    """TURBO colour map of valid disparities (grey where invalid)."""
    valid = np.isfinite(disp) & (disp > 0.5)
    vis = np.full((*disp.shape, 3), 30, dtype=np.uint8)
    if valid.any():
        lo, hi = np.percentile(disp[valid], [2, 98])
        norm = np.clip((disp - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
        vis[valid] = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)[valid]
    return vis


def compute_disparity(
    name: str,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    *,
    max_disparity: Optional[int] = None,
    disparity_range: Optional[Tuple[float, float]] = None,
    raft_iterations: int = 32,
    max_image_side: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Returns ``(disparity_px_float32, visualisation_bgr, info)``. Invalid pixels are <= 0 or NaN."""
    if name == "sgbm":
        disp, vis, info = _sgbm(left_bgr, right_bgr, max_disparity, disparity_range)
    elif name == "raft":
        disp, info = _raft(left_bgr, right_bgr, raft_iterations, max_image_side)
        disp = np.where(np.isfinite(disp) & (disp > 0), disp, 0.0).astype(np.float32)
        vis = disparity_visualisation(disp)
    else:
        raise ValueError(f"Unknown stereo matcher '{name}'.")
    info["matcher"] = name
    return disp, vis, info
