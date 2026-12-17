"""
Distributed-mode tests for per-job options: the worker must receive options.json through the
manifest, honour the analysis profile, skip the tile fan-out when no classifier is needed,
and the finalizer must report MEASURED point counts (it used to report 0).
"""

import json

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.calibration import RectifiedStereoCalibration
from backend.app.pipeline.options import PipelineOptions
from backend.app.services.job_manager import JobManager
from backend.app.tasks import execute_worker_pipeline, run_inspection_task

TOKEN = "opt-test-token"


class _SharedClient:
    """Wraps one TestClient so `with httpx.Client(...)` inside tasks hits the in-process master."""

    def __init__(self, client):
        self._c = client

    def __enter__(self):
        return self._c

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        return getattr(self._c, name)


@pytest.fixture
def master(tmp_path, monkeypatch):
    monkeypatch.setenv("SURFACE_WORKER_TOKEN", TOKEN)
    monkeypatch.setenv("SURFACE_EXECUTION", "local")
    mgr = JobManager(storage_dir=tmp_path / "jobs")
    for target in ("backend.app.main", "backend.app.routes.internal", "backend.app.routes.inspections"):
        monkeypatch.setattr(f"{target}.job_manager", mgr)
    return mgr


def _create(mgr, pair, calib_json, options):
    calib = RectifiedStereoCalibration(
        baseline_distance_mm=120.0, focal_length_px=500.0, image_width=320, image_height=240,
        principal_point=(160.0, 120.0),
    )
    return mgr.create_job(
        inspection_id="INSP-OPT-1", name="opt", surface_type="any", reconstruction_method="auto",
        left_bytes=pair["left_bytes"], left_filename="input_left.png",
        right_bytes=pair["right_bytes"], right_filename="input_right.png",
        calibration=calib, calibration_summary=None,
        raw_calibration_bytes=calib_json.encode(), dispatch_mode="none", options=options,
    )


def test_manifest_publishes_options_only_when_present(master, synthetic_stereo_pair, valid_rectified_calib_json):
    job = _create(master, synthetic_stereo_pair, valid_rectified_calib_json, PipelineOptions(profile="surface"))
    assert (master.storage_dir / job.id / "options.json").is_file()
    assert json.loads((master.storage_dir / job.id / "options.json").read_text())["profile"] == "surface"
    legacy = master.create_job(
        inspection_id="INSP-OPT-2", name="x", surface_type="x", reconstruction_method="x",
        left_bytes=synthetic_stereo_pair["left_bytes"], left_filename="a.png",
        right_bytes=synthetic_stereo_pair["right_bytes"], right_filename="b.png",
        calibration=RectifiedStereoCalibration(baseline_distance_mm=1, focal_length_px=1),
        calibration_summary=None, dispatch_mode="none",
    )
    assert not (master.storage_dir / legacy.id / "options.json").exists()


def test_single_worker_path_honours_reconstruction_profile(master, synthetic_stereo_pair, valid_rectified_calib_json):
    job = _create(master, synthetic_stereo_pair, valid_rectified_calib_json,
                  PipelineOptions.from_dict({"profile": "reconstruction", "mesh": {"method": "grid"}}))
    ok = execute_worker_pipeline(job.id, 1, client=TestClient(app), worker_name="w1", worker_token=TOKEN)
    assert ok
    done = master.get_job(job.id)
    assert done.status == "completed" and done.findings == []
    assert [s.status for s in done.steps].count("skipped") == 2
    assert done.mesh_method == "grid" and done.run_meta["point_count"] == done.point_count > 0
    assert not (master.storage_dir / job.id / "options.json.bak").exists()


def test_coordinator_skips_fanout_without_classifier(master, synthetic_stereo_pair, valid_rectified_calib_json, monkeypatch):
    job = _create(master, synthetic_stereo_pair, valid_rectified_calib_json,
                  PipelineOptions.from_dict({"profile": "surface", "mesh": {"method": "grid"}}))
    shared = _SharedClient(TestClient(app))
    monkeypatch.setattr("backend.app.tasks.httpx.Client", lambda *a, **k: shared)
    monkeypatch.setattr("backend.app.settings.get_worker_name", lambda: "coord-1")

    res = run_inspection_task.apply(args=(job.id, 1))
    assert res.successful(), res.traceback
    done = master.get_job(job.id)
    assert done.status == "completed", done.failure_message
    # Measured values reach the master (previously the finalizer path reported 0 / "completed").
    assert done.point_count > 0 and done.mesh_status == "completed" and done.triangle_count
    statuses = {s.id: s.status for s in done.steps}
    assert statuses["damage"] == "skipped" and statuses["results"] == "completed"
    assert done.classifier_status == "skipped"
    assert done.fanout_status in (None, "NOT_STARTED")  # no chord was ever created


def test_coordinator_degrades_gracefully_without_classifier(master, synthetic_stereo_pair, valid_rectified_calib_json, monkeypatch):
    """Crack profile on a node without PyTorch must finish with geometric findings, not hang in fan-out."""
    job = _create(master, synthetic_stereo_pair, valid_rectified_calib_json,
                  PipelineOptions.from_dict({"profile": "crack", "mesh": {"method": "grid"}}))
    shared = _SharedClient(TestClient(app))
    monkeypatch.setattr("backend.app.tasks.httpx.Client", lambda *a, **k: shared)
    monkeypatch.setattr("backend.app.tasks.classifier_availability", lambda: (False, "PyTorch is not installed on this node."))
    res = run_inspection_task.apply(args=(job.id, 1))
    assert res.successful(), res.traceback
    done = master.get_job(job.id)
    assert done.status == "completed", done.failure_message
    assert done.classifier_status == "unavailable" and "PyTorch" in (done.classifier_error or "")
    assert {s.id: s.status for s in done.steps}["damage"] == "skipped"
