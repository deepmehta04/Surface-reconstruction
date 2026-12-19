"""
RAFT-Stereo adapter plumbing test.

Uses a RANDOMLY INITIALISED checkpoint, so the disparity values are meaningless; what this proves is that
model loading (incl. the DataParallel 'module.' prefix), padding, CPU inference and conversion back to a
float32 disparity map work through StereoImage_to_pointCloud/reconstruct.py. Skipped when PyTorch or the
RAFT-Stereo dependencies are not installed.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("opt_einsum")

RAFT_ROOT = Path(__file__).resolve().parents[2] / "StereoImage_to_pointCloud" / "RAFT-Stereo"
pytestmark = pytest.mark.skipif(not (RAFT_ROOT / "core" / "raft_stereo.py").is_file(), reason="RAFT-Stereo source not present")


@pytest.fixture
def random_checkpoint(tmp_path, monkeypatch):
    sys.path.insert(0, str(RAFT_ROOT))
    try:
        from core.raft_stereo import RAFTStereo
        args = SimpleNamespace(hidden_dims=[128, 128, 128], context_norm="batch", n_downsample=2, n_gru_layers=3,
                               shared_backbone=False, corr_implementation="alt", corr_levels=4, corr_radius=4,
                               slow_fast_gru=False, mixed_precision=False)
        ckpt = tmp_path / "random.pth"
        torch.save(torch.nn.DataParallel(RAFTStereo(args)).state_dict(), ckpt)
    finally:
        sys.path.remove(str(RAFT_ROOT))
    monkeypatch.setenv("SURFACE_RAFT_ROOT", str(RAFT_ROOT))
    monkeypatch.setenv("SURFACE_RAFT_CHECKPOINT", str(ckpt))
    return ckpt


def test_status_reports_available(random_checkpoint):
    from app.pipeline.matchers import matcher_status
    assert matcher_status()["raft"]["available"] is True


def test_raft_returns_float32_disparity(random_checkpoint, synthetic_stereo_pair):
    import cv2
    from app.pipeline.matchers import compute_disparity
    left = cv2.imdecode(np.frombuffer(synthetic_stereo_pair["left_bytes"], np.uint8), cv2.IMREAD_COLOR)
    right = cv2.imdecode(np.frombuffer(synthetic_stereo_pair["right_bytes"], np.uint8), cv2.IMREAD_COLOR)
    disp, vis, info = compute_disparity("raft", left, right, raft_iterations=4, max_image_side=320)
    assert disp.shape == left.shape[:2] and disp.dtype == np.float32 and np.isfinite(disp).all()
    assert vis.shape == (*left.shape[:2], 3) and info["matcher"] == "raft"


def test_unavailable_message_tells_user_how_to_fix(monkeypatch):
    monkeypatch.setenv("SURFACE_RAFT_CHECKPOINT", "/nonexistent/model.pth")
    from app.pipeline.matchers import matcher_status
    st = matcher_status()["raft"]
    assert st["available"] is False and "setup_ml.sh" in st["unavailable_reason"]
