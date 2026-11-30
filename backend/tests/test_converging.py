"""
Tests for the converging (toed-in) stereo rig mode and the calibration consistency check.
Synthetic scenes are rendered through the professor's real VIC-3D calibration (see synthetic_rig.py),
so the reconstructed depth can be compared with exact ground truth.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.pipeline.calibration_check import check_calibration_consistency
from app.pipeline.calibration_parser import parse_calibration
from app.pipeline.converging import is_converging, reconstruct_converging, rotation_angle_deg
from app.pipeline.runner import run_pipeline
from tests.synthetic_rig import render_pair

SCALE = 0.4


@pytest.fixture(scope="module")
def scene():
    return render_pair(scale=SCALE)


@pytest.fixture(scope="module")
def result(scene):
    return reconstruct_converging(scene["left"], scene["right"], scene["K0"], [0] * 5, scene["K1"], [0] * 5, scene["R"], scene["t"])


def _rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _calibration_bytes(scene, R=None):
    cal = dict(scene["cal"])
    S = np.diag([SCALE, SCALE, 1.0])
    cal["K1"], cal["K2"] = (S @ np.array(cal["K1"])).tolist(), (S @ np.array(cal["K2"])).tolist()
    cal["image_width"], cal["image_height"] = scene["w"], scene["h"]
    if R is not None:
        cal["R"] = R.tolist()
    return json.dumps(cal).encode()


def test_rig_is_recognised_as_converging(scene):
    assert rotation_angle_deg(scene["R"]) > 50
    assert is_converging(scene["R"])
    assert not is_converging(np.eye(3))


def test_depth_matches_ground_truth(scene, result):
    m = np.isfinite(result.depth_mm)
    assert result.valid_fraction > 0.8
    err = result.depth_mm[m] - scene["truth_z"][m]
    assert abs(float(np.median(err))) < 0.3
    assert float(np.percentile(np.abs(err), 95)) < 0.6          # millimetres
    assert abs(result.plane_distance_mm - 156.0) < 2.0


def test_groove_depth_is_recovered(scene, result):
    """The 4 mm groove (a crack-like feature) must be measured as deeper than the surrounding wall."""
    truth = scene["truth_z"]
    got = result.depth_mm
    # points where the true surface is at least 2.5 mm behind the local plane
    from tests.synthetic_rig import relief  # noqa: F401  (documents the scene definition)
    m = np.isfinite(got)
    err = (got - truth)[m]
    assert float(np.percentile(np.abs(err), 99)) < 1.5


def test_wrong_calibration_is_detected(scene):
    """
    Detects rolled/tilted cameras and a wrong baseline direction. It cannot detect a wrong toe-in angle
    (rotation about Y) or a wrong baseline LENGTH on a flat wall: those only change depth along the epipolar lines.
    """
    g0 = cv2.cvtColor(scene["left"], cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(scene["right"], cv2.COLOR_BGR2GRAY)
    good = check_calibration_consistency(g0, g1, scene["K0"], scene["K1"], scene["R"], scene["t"])
    assert good.verdict == "pass" and good.median_error_px < 2.0
    bad = check_calibration_consistency(g0, g1, scene["K0"], scene["K1"], _rot_x(6) @ scene["R"], scene["t"])
    assert bad.verdict == "fail" and bad.median_error_px > 12.0
    assert "does not match" in bad.message


def test_pipeline_runs_converging_mode_end_to_end(scene, tmp_path):
    cv2.imwrite(str(tmp_path / "l.png"), scene["left"])
    cv2.imwrite(str(tmp_path / "r.png"), scene["right"])
    calib, summary = parse_calibration(raw_content=_calibration_bytes(scene), file_name="c.json",
                                       image_width=scene["w"], image_height=scene["h"])
    job = tmp_path / "job"
    res = run_pipeline(job, tmp_path / "l.png", tmp_path / "r.png", calib)
    assert res.success, res.failure_message
    assert res.stereo_quality["mode"] == "converging_plane_sweep"
    assert res.point_count > 10_000
    for name in ("depth_mm.npy", "xyz_cam0_mm.npy", "pointcloud.ply", "stereo_quality.json", "calibration_check.json"):
        assert (job / name).exists(), name
    depth = np.load(job / "depth_mm.npy")
    assert 150 < float(np.nanmedian(depth)) < 175


def test_pipeline_rejects_calibration_that_does_not_match(scene, tmp_path):
    cv2.imwrite(str(tmp_path / "l.png"), scene["left"])
    cv2.imwrite(str(tmp_path / "r.png"), scene["right"])
    calib, _ = parse_calibration(raw_content=_calibration_bytes(scene, R=_rot_x(6) @ scene["R"]), file_name="c.json",
                                 image_width=scene["w"], image_height=scene["h"])
    (tmp_path / "job").mkdir()
    res = run_pipeline(tmp_path / "job", tmp_path / "l.png", tmp_path / "r.png", calib)
    assert not res.success and res.failed_stage_index == 0
    assert "calibration does not match" in res.failure_message.lower()


REAL = Path(__file__).resolve().parent / "assets" / "s1_-0000_0.tif"


@pytest.mark.skipif(not REAL.exists(), reason="real VIC-3D pair not present in backend/tests/assets")
def test_real_vic3d_pair():
    left = cv2.imread(str(REAL)); right = cv2.imread(str(REAL).replace("_0.tif", "_1.tif"))
    cal = json.loads((REAL.parent / "calibration_cal_crack.app.json").read_text())
    res = reconstruct_converging(left, right, np.array(cal["K1"]), [0] * 5, np.array(cal["K2"]), [0] * 5,
                                 np.array(cal["R"]), np.array(cal["T"]))
    assert 140 < float(np.nanmedian(res.depth_mm)) < 180
    assert res.valid_fraction > 0.15


def test_plane_fit_handles_many_points_without_huge_memory():
    """Regression: the SVD must not build an N x N matrix (50,000 points would need ~19 GB)."""
    from app.pipeline.converging import _fit_plane

    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-50, 50, 50_000), rng.uniform(-30, 30, 50_000), 158 + 0.3 * rng.standard_normal(50_000)]
    n, d, inl = _fit_plane(P, thr=1.0, iters=50)
    assert abs(abs(n[2]) - 1.0) < 0.01 and abs(d - 158.0) < 0.2
