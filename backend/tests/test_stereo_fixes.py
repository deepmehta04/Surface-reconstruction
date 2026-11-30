"""
Tests for the stereo robustness fixes:
- adaptive disparity range (close-range pairs whose disparity exceeds the old fixed 128 px)
- quality gate (textureless pairs, misaligned pairs)
- cleaned, camera-oriented point cloud before Poisson
"""

import json

import cv2
import numpy as np
import pytest

from app.pipeline.calibration_parser import parse_calibration
from app.pipeline.runner import run_pipeline
from app.pipeline.stereo import compute_stereo_sgbm_adaptive
from app.pipeline.stereo_quality import (
    assess_stereo_quality,
    estimate_vertical_misalignment,
    texture_fraction,
)

W, H = 640, 360


def _fractal(seed=0, amps=((8, 0.5), (32, 0.3), (128, 0.2))):
    rng = np.random.default_rng(seed)
    out = np.zeros((H, W), np.float32)
    for size, amp in amps:
        noise = rng.standard_normal((H // size + 2, W // size + 2)).astype(np.float32)
        out += amp * cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
    return out


def _pair(base, disparity, noise=2.0, dy=0):
    rng = np.random.default_rng(1)
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    right = cv2.remap(base.astype(np.float32), xs + disparity, ys + dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    left = base + rng.normal(0, noise, base.shape)
    right = right + rng.normal(0, noise, base.shape)
    to_bgr = lambda a: cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return to_bgr(left), to_bgr(right)


TEXTURED = 128 + 40 * _fractal()
SMOOTH = 128 + 6 * _fractal(seed=3, amps=((64, 0.6), (200, 0.4)))


@pytest.mark.parametrize("true_disparity", [30, 60, 160, 220])
def test_adaptive_range_recovers_large_and_small_disparities(true_disparity):
    left, right = _pair(TEXTURED, true_disparity)
    disp, _, info = compute_stereo_sgbm_adaptive(left, right)
    x0 = info.disparity_range_full_res.max_disparity + 8
    valid = disp[:, x0:] > 0.5
    assert valid.mean() > 0.8
    assert abs(float(np.median(disp[:, x0:][valid])) - true_disparity) < 1.0
    assert info.range_source == "matches"


def test_old_fixed_range_was_wrong_for_large_disparity():
    """Documents the bug that the adaptive version fixes."""
    from app.pipeline.stereo import compute_stereo_sgbm

    left, right = _pair(TEXTURED, 200)
    old, _ = compute_stereo_sgbm(left, right)            # fixed 0..128
    valid = old > 0.5
    assert abs(float(np.median(old[valid])) - 200) > 20   # wrong, yet "valid"


def test_good_pair_passes_quality_gate():
    left, right = _pair(TEXTURED, 60)
    disp, _, info = compute_stereo_sgbm_adaptive(left, right)
    q = assess_stereo_quality(left, disp, estimate_vertical_misalignment(info.matches, W), info.disparity_range_full_res)
    assert q.verdict == "pass", q.messages


def test_textureless_pair_is_rejected():
    left, right = _pair(SMOOTH, 60, noise=4.0)
    assert texture_fraction(left) < 0.05
    disp, _, info = compute_stereo_sgbm_adaptive(left, right)
    q = assess_stereo_quality(left, disp, estimate_vertical_misalignment(info.matches, W), info.disparity_range_full_res)
    assert q.verdict == "fail"
    assert any("texture" in m.lower() for m in q.messages)


@pytest.mark.parametrize("dy,expected", [(0, 0.0), (2, 2.0), (6, 6.0)])
def test_vertical_misalignment_is_measured(dy, expected):
    left, right = _pair(TEXTURED, 60, dy=dy)
    _, _, info = compute_stereo_sgbm_adaptive(left, right)
    measured = estimate_vertical_misalignment(info.matches, W)
    assert measured is not None and abs(measured - expected) < 0.6


def test_misaligned_pair_fails_gate():
    left, right = _pair(TEXTURED, 60, dy=8)
    disp, _, info = compute_stereo_sgbm_adaptive(left, right)
    q = assess_stereo_quality(left, disp, estimate_vertical_misalignment(info.matches, W), info.disparity_range_full_res)
    assert q.verdict == "fail"
    assert any("rectif" in m.lower() for m in q.messages)


def _calibration():
    raw = json.dumps({
        "camera_model": "pinhole_stereo", "baseline_distance_mm": 120.0, "focal_length_px": 900.0,
        "image_width": W, "image_height": H, "principal_point": [W / 2, H / 2],
    }).encode()
    calib, _ = parse_calibration(raw_content=raw, file_name="c.json", image_width=W, image_height=H)
    return calib


def test_pipeline_succeeds_on_close_range_pair(tmp_path):
    left, right = _pair(TEXTURED, 200)
    cv2.imwrite(str(tmp_path / "l.png"), left); cv2.imwrite(str(tmp_path / "r.png"), right)
    (tmp_path / "job").mkdir()
    res = run_pipeline(tmp_path / "job", tmp_path / "l.png", tmp_path / "r.png", _calibration())
    assert res.success, res.failure_message
    assert res.stereo_quality["verdict"] in ("pass", "warn")
    assert (tmp_path / "job" / "stereo_quality.json").exists()


def test_pipeline_fails_clearly_on_textureless_pair(tmp_path):
    left, right = _pair(SMOOTH, 60, noise=4.0)
    cv2.imwrite(str(tmp_path / "l.png"), left); cv2.imwrite(str(tmp_path / "r.png"), right)
    (tmp_path / "job").mkdir()
    res = run_pipeline(tmp_path / "job", tmp_path / "l.png", tmp_path / "r.png", _calibration())
    assert not res.success and res.failed_stage_index == 1
    assert "Stereo quality check failed" in res.failure_message


def test_cloud_cleaning_removes_outliers_and_orients_normals(tmp_path):
    o3d = pytest.importorskip("open3d")
    from app.pipeline.mesh_reconstruction import prepare_cloud_for_poisson

    w, h = 120, 80
    rng = np.random.default_rng(0)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = 1600 + rng.normal(0, 2, (h, w))
    spikes = rng.random((h, w)) < 0.02
    z[spikes] += rng.choice([-1, 1], spikes.sum()) * rng.uniform(100, 400, spikes.sum())
    pts = np.stack([(u - w / 2) * z / 200, -(v - h / 2) * z / 200, -z], -1).reshape(-1, 3)   # viewer frame
    pcd = o3d.geometry.PointCloud(); pcd.points = o3d.utility.Vector3dVector(pts)
    src, dst = tmp_path / "in.ply", tmp_path / "out.ply"
    o3d.io.write_point_cloud(str(src), pcd)

    stats = prepare_cloud_for_poisson(src, dst)
    assert stats["outliers_removed"] > 0.5 * spikes.sum()

    cleaned = o3d.io.read_point_cloud(str(dst))
    p, n = np.asarray(cleaned.points), np.asarray(cleaned.normals)
    facing_camera = ((-p) * n).sum(1) > 0
    assert facing_camera.mean() > 0.99


def test_disparity_range_includes_zero_when_background_is_at_infinity():
    """
    A far background (disparity ~0) produces no usable feature matches, only a foreground at ~16 px does.
    The search range must still include 0, otherwise the background gets random matches and shows up as
    false surface deviations (found by the project's own deviation tests).
    """
    from app.pipeline.stereo_quality import FeatureMatches, estimate_disparity_range

    rng = np.random.default_rng(0)
    n = 200
    xr = rng.uniform(100, 300, n).astype(np.float32)
    yl = rng.uniform(50, 200, n).astype(np.float32)
    m = FeatureMatches(xl=xr + 16.0 + rng.normal(0, 0.3, n).astype(np.float32), yl=yl, xr=xr, yr=yl)
    r = estimate_disparity_range(m, image_width=320)
    assert r.source == "matches" and r.min_disparity == 0 and r.max_disparity >= 28


def test_disparity_range_stays_tight_for_a_close_range_pair():
    from app.pipeline.stereo_quality import FeatureMatches, estimate_disparity_range

    rng = np.random.default_rng(1)
    n = 200
    xr = rng.uniform(400, 1500, n).astype(np.float32)
    yl = rng.uniform(50, 1000, n).astype(np.float32)
    m = FeatureMatches(xl=xr + 340.0 + rng.normal(0, 8, n).astype(np.float32), yl=yl, xr=xr, yr=yl)
    r = estimate_disparity_range(m, image_width=1920)
    assert r.min_disparity > 250 and r.max_disparity < 460         # not widened down to 0 when the data is solid
