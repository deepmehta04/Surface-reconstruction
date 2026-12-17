"""
Tests for the general (non-crack) reconstruction features:
options validation, calibration formats/units, matchers, meshing methods,
analysis profiles, remesh, export, capabilities and delete.
"""

import json
import time
from pathlib import Path

import numpy as np
import pytest

from app.pipeline.calibration_formats import CalibrationFormatError, normalize_calibration_dict
from app.pipeline.calibration_parser import CalibrationValidationError, parse_calibration
from app.pipeline.grid_mesh import build_grid_mesh, choose_step
from app.pipeline.matchers import auto_num_disparities, matcher_status
from app.pipeline.options import OptionsError, PipelineOptions
from app.pipeline.runner import run_pipeline

REPO = Path(__file__).resolve().parents[2]
RECT_EXAMPLE = REPO / "StereoImage_to_pointCloud" / "calibration.rectified.example.json"
STEREO_EXAMPLE = REPO / "StereoImage_to_pointCloud" / "calibration.stereo.example.json"


# ----------------------------------------------------------------- options
def test_options_defaults_and_legacy():
    assert PipelineOptions().profile == "reconstruction"
    legacy = PipelineOptions.legacy_defaults()
    assert legacy.run_deviations and legacy.run_damage
    assert PipelineOptions.from_json(None).run_damage  # no options.json => old behaviour


@pytest.mark.parametrize("bad", [
    {"matcher": "magic"}, {"profile": "x"}, {"mesh": {"depth": 3}},
    {"mesh": {"method": "voxel"}}, {"max_image_side": 10}, {"mesh": {"density_trim_percent": 99}},
])
def test_options_reject_invalid(bad):
    with pytest.raises(OptionsError):
        PipelineOptions.from_dict(bad)


def test_options_roundtrip():
    o = PipelineOptions.from_dict({"profile": "surface", "mesh": {"method": "grid", "max_depth_jump": 0.05}})
    assert PipelineOptions.from_json(o.to_json()).to_dict() == o.to_dict()


# ----------------------------------------------------------------- calibration
def test_team_rectified_example_is_accepted_with_doffs():
    cal, summary = parse_calibration(RECT_EXAMPLE.read_text())
    assert summary.baseline_distance_mm == pytest.approx(193.001)
    assert cal.doffs_px == pytest.approx(124.343)
    assert summary.source_format == "k_matrix_rectified"


def test_team_stereo_example_converts_metres_to_mm():
    cal, summary = parse_calibration(STEREO_EXAMPLE.read_text())
    assert summary.mode == "full_stereo_rig"
    assert summary.baseline_distance_mm == pytest.approx(120.0)  # 0.12 m


def test_unitless_small_baseline_is_rejected_not_misread():
    with pytest.raises(CalibrationValidationError, match="units"):
        parse_calibration({"baseline": 0.12, "focal_length": 900})


def test_baseline_in_metres_is_scaled():
    _, s = parse_calibration({"baseline": 0.12, "units": "meters", "focal_length": 900})
    assert s.baseline_distance_mm == pytest.approx(120.0)


def test_unknown_units_rejected():
    with pytest.raises(CalibrationFormatError):
        normalize_calibration_dict({"K_left": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "baseline": 1, "units": "furlongs"})


def test_middlebury_calib_txt():
    txt = ("cam0=[3979.911 0 1244.772; 0 3979.911 1019.507; 0 0 1]\n"
           "cam1=[3979.911 0 1369.115; 0 3979.911 1019.507; 0 0 1]\n"
           "doffs=124.343\nbaseline=193.001\nwidth=2964\nheight=1988\nndisp=280\n")
    cal, s = parse_calibration(txt.encode(), "calib.txt")
    assert s.baseline_distance_mm == pytest.approx(193.001)
    assert cal.disparity_range == (0.0, 280.0)


def test_native_calibration_unchanged():
    _, s = parse_calibration({"baseline_distance_mm": 100, "focal_length_px": 800})
    assert s.baseline_distance_mm == 100 and s.source_format == "native"


# ----------------------------------------------------------------- matchers
def test_matcher_status_shape():
    st = matcher_status()
    assert st["sgbm"]["available"] is True
    assert "available" in st["raft"]


def test_auto_disparities_multiple_of_16():
    for w in (320, 1280, 2964):
        assert auto_num_disparities(w, None, None) % 16 == 0
    assert auto_num_disparities(1280, 200, None) == 208
    assert auto_num_disparities(1280, None, (0, 280)) == 320


# ----------------------------------------------------------------- pipeline
def _run(tmp_path, pair, calib_json, opts):
    cal, _ = parse_calibration(calib_json)
    tmp_path.mkdir(parents=True, exist_ok=True)
    left, right = tmp_path / "l.png", tmp_path / "r.png"
    left.write_bytes(pair["left_bytes"]); right.write_bytes(pair["right_bytes"])
    log = []
    res = run_pipeline(tmp_path / "job", left, right, cal, lambda i, sid, st, m=None: log.append((sid, st)),
                       PipelineOptions.from_dict(opts))
    return res, dict(log), tmp_path / "job"


@pytest.mark.parametrize("method", ["poisson", "grid"])
def test_reconstruction_profile_has_no_analysis(tmp_path, synthetic_stereo_pair, valid_rectified_calib_json, method):
    res, steps, job = _run(tmp_path, synthetic_stereo_pair, valid_rectified_calib_json,
                           {"profile": "reconstruction", "mesh": {"method": method}})
    assert res.success and res.point_count > 0
    assert steps["deviations"] == "skipped" and steps["damage"] == "skipped"
    assert res.findings == [] and not (job / "deviations.json").exists()
    assert res.mesh_status == "completed" and (job / "mesh.ply").stat().st_size > 0
    meta = json.loads((job / "stage_meta.json").read_text())
    assert meta["mesh_method"] == method and meta["units"] == "mm"
    assert meta["point_count"] == res.point_count
    assert len(meta["bounds_mm"]["size"]) == 3 and meta["intrinsics"]["fx"] > 0


def test_surface_profile_runs_deviation_without_classifier(tmp_path, synthetic_stereo_pair, valid_rectified_calib_json):
    res, steps, job = _run(tmp_path, synthetic_stereo_pair, valid_rectified_calib_json, {"profile": "surface"})
    assert steps["deviations"] == "completed" and steps["damage"] == "skipped"
    assert (job / "deviations.json").exists()
    assert all(f.type == "surface_irregularity" and f.confidence is None for f in res.findings)


def test_downscale_rescales_intrinsics_but_not_baseline():
    from app.pipeline.rectification import RectifiedRigParams
    from app.pipeline.runner import _downscale_pair
    img = np.zeros((400, 800, 3), np.uint8)
    p = RectifiedRigParams(img, img, 120.0, 1000.0, 1000.0, 400.0, 200.0, 50.0, (0.0, 200.0))
    left, right, q, scale = _downscale_pair(img, img, p, 400)
    assert left.shape[:2] == (200, 400) and scale == 0.5
    assert q.fx == 500 and q.cx == 200 and q.doffs == 25 and q.disparity_range == (0.0, 100.0)
    assert q.baseline_mm == 120.0  # a physical length never rescales
    same = _downscale_pair(img, img, p, 4000)
    assert same[3] == 1.0


def test_doffs_changes_depth(tmp_path, synthetic_stereo_pair):
    base = {"baseline_distance_mm": 100, "focal_length_px": 300, "image_width": 320, "image_height": 240}
    a, _, ja = _run(tmp_path / "a", synthetic_stereo_pair, json.dumps(base), {})
    b, _, jb = _run(tmp_path / "b", synthetic_stereo_pair, json.dumps({**base, "doffs": 20}), {})
    za = json.loads((ja / "stage_meta.json").read_text())["depth_mm"]["median"]
    zb = json.loads((jb / "stage_meta.json").read_text())["depth_mm"]["median"]
    assert zb < za  # larger effective disparity => closer


def test_grid_mesh_normals_face_camera(tmp_path):
    import open3d as o3d
    h, w = 40, 60
    disp = np.full((h, w), 20.0, np.float32)
    img = np.full((h, w, 3), 128, np.uint8)
    out = tmp_path / "g.ply"
    stats = build_grid_mesh(disp, 100, 500, 500, 30, 20, img, out)
    mesh = o3d.io.read_triangle_mesh(str(out))
    mesh.compute_vertex_normals()
    assert stats["num_triangles"] > 2000
    n, v = np.asarray(mesh.vertex_normals), np.asarray(mesh.vertices)
    assert np.median((n * -v).sum(1)) > 0


def test_grid_mesh_breaks_at_depth_jump(tmp_path):
    disp = np.full((40, 60), 20.0, np.float32)
    disp[:, 30:] = 40.0  # step edge: depth halves
    out = tmp_path / "g.ply"
    s = build_grid_mesh(disp, 100, 500, 500, 30, 20, np.zeros((40, 60, 3), np.uint8), out, max_depth_jump=0.03)
    full = build_grid_mesh(np.full((40, 60), 20.0, np.float32), 100, 500, 500, 30, 20, np.zeros((40, 60, 3), np.uint8), tmp_path / "f.ply")
    assert s["num_triangles"] < full["num_triangles"]


def test_choose_step():
    assert choose_step(100_000) == 1 and choose_step(1_800_000) >= 3


# ----------------------------------------------------------------- API
def _submit(client, pair, calib, options):
    files = {
        "left_image": ("l.png", pair["left_bytes"], "image/png"),
        "right_image": ("r.png", pair["right_bytes"], "image/png"),
        "calibration_file": ("c.json", calib.encode(), "application/json"),
    }
    r = client.post("/api/inspections", data={"name": "t", "options": json.dumps(options)}, files=files)
    assert r.status_code == 201, r.text
    jid = r.json()["id"]
    for _ in range(120):
        d = client.get(f"/api/inspections/{jid}").json()
        if d["status"] in ("completed", "failed"):
            return d
        time.sleep(0.25)
    raise AssertionError("job did not finish")


def test_capabilities(test_client):
    c = test_client.get("/api/capabilities").json()
    assert {p["id"] for p in c["analysis_profiles"]} == {"reconstruction", "surface", "crack"}
    assert c["matchers"]["sgbm"]["available"] and "glb" in c["exports"]["mesh"]


def test_api_options_remesh_export_delete(test_client, synthetic_stereo_pair, valid_rectified_calib_json):
    d = _submit(test_client, synthetic_stereo_pair, valid_rectified_calib_json,
                {"profile": "reconstruction", "mesh": {"method": "poisson"}})
    assert d["status"] == "completed", d.get("failure_message")
    assert d["analysis_profile"] == "reconstruction" and d["findings"] == []
    assert [s["status"] for s in d["steps"]].count("skipped") == 2
    assert d["run_meta"]["bounds_mm"] and d["disparity_url"] and d["point_count"] > 0
    jid = d["id"]

    r = test_client.post(f"/api/inspections/{jid}/remesh", json={"method": "grid"})
    assert r.status_code == 200, r.text
    assert r.json()["mesh_method"] == "grid" and r.json()["mesh_revision"] == 1
    assert "?v=1" in r.json()["mesh_url"]

    assert test_client.post(f"/api/inspections/{jid}/remesh", json={"depth": 2}).status_code == 400

    for what, fmt in (("mesh", "glb"), ("mesh", "obj"), ("mesh", "stl"), ("pointcloud", "xyz"), ("mesh", "ply")):
        e = test_client.get(f"/api/inspections/{jid}/export", params={"what": what, "format": fmt})
        assert e.status_code == 200 and len(e.content) > 100, (what, fmt)
    assert test_client.get(f"/api/inspections/{jid}/export", params={"format": "fbx"}).status_code == 400

    assert test_client.delete(f"/api/inspections/{jid}").status_code == 204
    assert test_client.get(f"/api/inspections/{jid}").status_code == 404


def test_api_rejects_bad_options_and_unknown_unit(test_client, synthetic_stereo_pair, valid_rectified_calib_json):
    files = {
        "left_image": ("l.png", synthetic_stereo_pair["left_bytes"], "image/png"),
        "right_image": ("r.png", synthetic_stereo_pair["right_bytes"], "image/png"),
        "calibration_file": ("c.json", valid_rectified_calib_json.encode(), "application/json"),
    }
    r = test_client.post("/api/inspections", data={"options": json.dumps({"profile": "nope"})}, files=files)
    assert r.status_code == 400 and "profile" in r.json()["detail"]


def test_legacy_post_without_options_still_runs_crack_profile(test_client, synthetic_stereo_pair, valid_rectified_calib_json):
    files = {
        "left_image": ("l.png", synthetic_stereo_pair["left_bytes"], "image/png"),
        "right_image": ("r.png", synthetic_stereo_pair["right_bytes"], "image/png"),
        "calibration_file": ("c.json", valid_rectified_calib_json.encode(), "application/json"),
    }
    r = test_client.post("/api/inspections", data={"name": "legacy"}, files=files)
    assert r.status_code == 201 and r.json()["analysis_profile"] == "crack"


# ----------------------------------------------------------------- celery TLS url
def test_rediss_url_gets_cert_policy():
    from app.celery_app import with_tls_defaults
    assert with_tls_defaults("redis://h:6379/0") == "redis://h:6379/0"
    assert "ssl_cert_reqs=required" in with_tls_defaults("rediss://u:p@h:6380/0")
    keep = with_tls_defaults("rediss://u:p@h:6380/0?ssl_cert_reqs=none")
    assert "ssl_cert_reqs=none" in keep and keep.count("ssl_cert_reqs") == 1
