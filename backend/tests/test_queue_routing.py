"""RAFT jobs must go to the 'gpu' queue; everything else to Celery's default queue."""
import pytest
from fastapi.testclient import TestClient

from app.dispatch import QUEUE_DEFAULT, QUEUE_GPU, publish_inspection, queue_for_options


def test_queue_for_options():
    assert queue_for_options({"matcher": "raft"}) == QUEUE_GPU
    assert queue_for_options({"matcher": "sgbm", "profile": "crack"}) == QUEUE_DEFAULT
    assert queue_for_options(None) == QUEUE_DEFAULT       # legacy jobs keep working
    assert queue_for_options({}) == QUEUE_DEFAULT


def test_publish_uses_the_selected_queue(monkeypatch):
    sent = []
    from app import tasks
    monkeypatch.setattr(tasks.run_inspection_task, "apply_async", lambda args, queue: sent.append(("apply_async", args, queue)))
    monkeypatch.setattr(tasks.run_inspection_task, "delay", lambda *a: sent.append(("delay", a, "celery")))
    assert publish_inspection("INSP-1", 3, {"matcher": "raft"}) == "gpu"
    assert publish_inspection("INSP-2", 1, {"matcher": "sgbm"}) == "celery"
    assert sent == [("apply_async", ("INSP-1", 3), "gpu"), ("delay", ("INSP-2", 1), "celery")]


def test_capabilities_treats_raft_as_remote_in_celery_mode(monkeypatch):
    from app.main import app
    from app.routes import capabilities as caps
    monkeypatch.setenv("SURFACE_EXECUTION", "celery")
    monkeypatch.setattr(caps, "_queue_workers", lambda: {"celery": 1, "gpu": 0})
    data = TestClient(app).get("/api/capabilities").json()
    raft = data["matchers"]["raft"]
    assert raft["available"] is True and raft["remote"] is True and raft["unavailable_reason"] is None
    assert data["queues"] == {"celery": 1, "gpu": 0}


def test_capabilities_local_mode_unchanged(monkeypatch):
    from app.main import app
    monkeypatch.setenv("SURFACE_EXECUTION", "local")
    data = TestClient(app).get("/api/capabilities").json()
    assert data["queues"] is None and "remote" not in data["matchers"]["raft"]


def test_low_memory_clamps_remesh(test_client, synthetic_stereo_pair, valid_rectified_calib_json, monkeypatch):
    """On a 512 MB host the re-mesh solver must receive depth <= 7 and <= 100k points."""
    import json, time
    files = {
        "left_image": ("l.png", synthetic_stereo_pair["left_bytes"], "image/png"),
        "right_image": ("r.png", synthetic_stereo_pair["right_bytes"], "image/png"),
        "calibration_file": ("c.json", valid_rectified_calib_json.encode(), "application/json"),
    }
    r = test_client.post("/api/inspections", data={"name": "t", "options": json.dumps({"mesh": {"method": "grid"}})}, files=files)
    assert r.status_code == 201, r.text
    for _ in range(120):
        done = test_client.get(f"/api/inspections/{r.json()['id']}").json()
        if done["status"] in ("completed", "failed"):
            break
        time.sleep(0.25)
    assert done["status"] == "completed", done.get("failure_message")

    import sys
    jm = sys.modules["app.services.job_manager"]  # the package re-exports an instance under the same name
    seen = {}
    real = jm.reconstruct_surface_mesh

    def spy(**kw):
        seen.update(kw)
        return real(**kw)

    monkeypatch.setattr(jm, "reconstruct_surface_mesh", spy)
    monkeypatch.setenv("SURFACE_LOW_MEMORY", "1")
    r = test_client.post(f"/api/inspections/{done['id']}/remesh", json={"method": "poisson", "depth": 10, "max_points": 500000})
    assert r.status_code == 200, r.text
    assert seen["depth"] == 7 and seen["max_points"] == 100_000

    monkeypatch.delenv("SURFACE_LOW_MEMORY")
    seen.clear()
    r = test_client.post(f"/api/inspections/{done['id']}/remesh", json={"method": "poisson", "depth": 9, "max_points": 200000})
    assert r.status_code == 200 and seen["depth"] == 9 and seen["max_points"] == 200_000
