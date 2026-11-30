"""
Guards for the integration of the stereo fixes / converging-rig mode with the distributed code.

1. Static guard: every call that app/tasks.py makes into a project function must match that function's
   signature. (The coordinator once called run_pipeline_stages_0_to_3(left_bgr=..., calib_dict=...), a
   signature that does not exist; mocked tests did not notice and a real job would have crashed.)
2. Converging mode keeps the "disparity.npy" contract used by the damage stage / distributed finalizer.
"""
import ast
import inspect
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import app.tasks as tasks_module
from app.pipeline.calibration_parser import parse_calibration
from app.pipeline.runner import run_pipeline
from tests.synthetic_rig import render_pair


def _task_call_sites():
    tree = ast.parse(Path(tasks_module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            yield node


def test_calls_from_tasks_match_project_function_signatures():
    problems = []
    for node in _task_call_sites():
        fn = getattr(tasks_module, node.func.id, None)
        if fn is None or not inspect.isfunction(fn):
            continue                                    # builtins, classes, celery tasks, local helpers
        if getattr(fn, "__module__", "").split(".")[0] != "app":
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            continue                                    # *args / **kwargs: cannot be checked statically
        try:
            inspect.signature(fn).bind(*[None] * len(node.args), **{k.arg: None for k in node.keywords})
        except TypeError as exc:
            problems.append(f"tasks.py:{node.lineno} {node.func.id}(): {exc}")
    assert not problems, "Mismatched calls into project functions:\n" + "\n".join(problems)


def test_coordinator_uses_attributes_that_exist_on_stage_result():
    from app.pipeline.runner import Stage0to3Result

    fields = set(Stage0to3Result.__dataclass_fields__)
    src = Path(tasks_module.__file__).read_text(encoding="utf-8")
    used = {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name) and n.value.id == "stage_res"}
    assert used <= fields, f"tasks.py reads stage_res attributes that do not exist: {sorted(used - fields)}"


SCALE = 0.4


def _calibration(scene):
    cal = dict(scene["cal"])
    S = np.diag([SCALE, SCALE, 1.0])
    cal["K1"], cal["K2"] = (S @ np.array(cal["K1"])).tolist(), (S @ np.array(cal["K2"])).tolist()
    cal["image_width"], cal["image_height"] = scene["w"], scene["h"]
    calib, _ = parse_calibration(raw_content=json.dumps(cal).encode(), file_name="c.json",
                                 image_width=scene["w"], image_height=scene["h"])
    return calib


def test_converging_mode_preserves_disparity_contract_and_runs_all_stages(tmp_path):
    scene = render_pair(scale=SCALE)
    cv2.imwrite(str(tmp_path / "l.png"), scene["left"])
    cv2.imwrite(str(tmp_path / "r.png"), scene["right"])
    job = tmp_path / "job"
    job.mkdir()
    res = run_pipeline(job, tmp_path / "l.png", tmp_path / "r.png", _calibration(scene))
    assert res.success, res.failure_message
    assert res.rig_mode == "converging"
    assert res.stereo_quality["mode"] == "converging_plane_sweep"
    assert res.deviation_summary is not None                       # stage 3 ran from the depth grid
    assert res.classifier_status in ("completed", "unavailable", "failed")   # stage 4 ran
    depth = np.load(job / "depth_mm.npy")
    disp = np.load(job / "disparity.npy")
    fx = scene["K0"][0, 0]
    m = np.isfinite(depth) & np.isfinite(disp)
    assert m.sum() > 1000
    # contract: Z = fx * baseline / d with baseline = 1 mm
    assert np.allclose(fx * 1.0 / disp[m], depth[m], rtol=1e-3)


# ---------------------------------------------------------------------------
# Defects found while integrating real calibrated data
# ---------------------------------------------------------------------------

def test_deviation_statistics_are_finite_when_the_depth_map_has_holes():
    """Holes (no measurement) inside a deviation region used to turn max/mean into NaN."""
    from app.pipeline.deviations import analyze_deviations

    h, w = 300, 400
    v, u = np.mgrid[0:h, 0:w]
    z = (150.0 + 0.02 * (u - w / 2)).astype(np.float32)
    z[100:200, 150:250] += 20.0                         # a 20 mm depression
    z += np.random.default_rng(0).normal(0, 0.2, z.shape).astype(np.float32)
    # Narrow holes (1 to 2 px) and speckle inside the depression: the morphological closing bridges these,
    # so they end up inside the region mask although they carry no measurement.
    rng = np.random.default_rng(1)
    z[120:122, 160:240] = np.nan
    z[140:142, 160:240] = np.nan
    speckle = rng.random(z.shape) < 0.03
    speckle[:100] = False
    z[speckle] = np.nan
    z[20:25, :] = np.nan
    res = analyze_deviations(depth_grid_mm=z, fx=900.0, fy=900.0, cx=w / 2, cy=h / 2, k=3.0, min_mm=5.0, min_area_px=200)
    regions = list(res.regions)
    assert regions, "the 20 mm depression must be found"
    for r in regions:
        for value in (r["max_abs_deviation_mm"], r["mean_deviation_mm"], *r["centroid_3d_viewer"]):
            assert np.isfinite(value), f"non-finite region statistic: {r}"


class _AlwaysCrackedClassifier:
    status = "completed"
    error = None
    device = "cpu"

    def predict_batch(self, crops, batch_size=16):
        return [0.95] * len(crops)


def test_classifier_plausibility_guard_rejects_cracked_everywhere(monkeypatch):
    from app.pipeline.damage import detect_damage

    img = np.random.default_rng(0).integers(60, 200, (512, 768, 3), dtype=np.uint8)
    monkeypatch.delenv("SURFACE_MAX_POSITIVE_TILE_FRACTION", raising=False)
    off = detect_damage(img, [], classifier=_AlwaysCrackedClassifier())
    assert off.classifier_status == "completed"                       # default behaviour is unchanged

    monkeypatch.setenv("SURFACE_MAX_POSITIVE_TILE_FRACTION", "0.5")
    on = detect_damage(img, [], classifier=_AlwaysCrackedClassifier())
    assert on.classifier_status == "failed"
    assert "implausible" in (on.classifier_error or "")
    assert not any(f.type == "potential_crack" for f in on.findings)
