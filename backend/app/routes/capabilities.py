"""GET /api/capabilities - tells the UI what THIS node can do, so it never offers a dead option."""

import threading
import time

from fastapi import APIRouter

from .. import settings
from ..pipeline.damage import classifier_availability
from ..pipeline.exporters import MESH_FORMATS, POINTCLOUD_FORMATS
from ..pipeline.matchers import matcher_status
from ..pipeline.options import MeshOptions, PipelineOptions

router = APIRouter(prefix="/api", tags=["capabilities"])

APP_VERSION = "2.0.0"


def _classifier_status() -> dict:
    ok, reason = classifier_availability()
    return {"available": ok, "reason": reason}


_QW_LOCK = threading.Lock()
_QW_CACHE: dict = {"t": 0.0, "data": None}


def _queue_workers():
    """
    Best-effort count of workers consuming each queue: {"celery": n, "gpu": n}, or None when unknown.
    A worker that is busy with a long job (solo pool) may not answer within the timeout, so 0 means
    "none answered", not "none exist". Cached for 10 s because the broadcast blocks.
    """
    with _QW_LOCK:
        if time.time() - _QW_CACHE["t"] < 10:
            return _QW_CACHE["data"]
        try:
            from ..celery_app import celery_app
            replies = celery_app.control.inspect(timeout=1.0).active_queues() or {}
            counts = {"celery": 0, "gpu": 0}
            for queues in replies.values():
                names = {q.get("name") for q in queues}
                for q in counts:
                    counts[q] += 1 if q in names else 0
            data = counts
        except Exception:
            data = None
        _QW_CACHE.update(t=time.time(), data=data)
        return data


@router.get("/capabilities")
def capabilities():  # sync on purpose: the queue inspection above blocks (FastAPI runs this in its threadpool)
    clf = _classifier_status()
    in_celery = settings.get_execution_mode() == "celery"
    matchers = matcher_status()
    queues = _queue_workers() if in_celery else None
    if in_celery:
        # The master (often a small host without PyTorch) does not run RAFT: a worker on the 'gpu' queue does.
        matchers["raft"]["local_available"] = matchers["raft"]["available"]
        matchers["raft"]["available"] = True
        matchers["raft"]["remote"] = True
        matchers["raft"]["unavailable_reason"] = None
        matchers["raft"]["description"] = "Neural stereo matching on a GPU worker (queue 'gpu'). Higher quality; waits if no GPU worker is connected."
    note_celery = (
        "Availability is checked on the worker that runs the job. RAFT-Stereo jobs go to the 'gpu' queue."
        if in_celery else None
    )
    return {
        "version": APP_VERSION,
        "execution_mode": settings.get_execution_mode(),
        "matchers": matchers,
        "queues": queues,
        "classifier": clf,
        "analysis_profiles": [
            {
                "id": "reconstruction",
                "label": "3D reconstruction",
                "description": "Disparity, point cloud and mesh for any subject. No analysis.",
                "available": True,
            },
            {
                "id": "surface",
                "label": "Surface deviation",
                "description": "Adds a reference-plane fit and measures bumps and dents in millimetres. Best for walls, floors, panels.",
                "available": True,
            },
            {
                "id": "crack",
                "label": "Crack detection",
                "description": "Surface deviation plus a neural crack classifier for concrete/masonry textures.",
                "available": True,
                "note": None if clf["available"] else f"Classifier unavailable ({clf['reason']}); only geometric findings will be produced.",
            },
        ],
        "mesh_methods": [
            {"id": "poisson", "label": "Poisson (smooth, watertight)"},
            {"id": "grid", "label": "Depth grid (fast, sharp edges)"},
        ],
        "exports": {"mesh": list(MESH_FORMATS), "pointcloud": list(POINTCLOUD_FORMATS)},
        "limits": {"max_upload_mb": settings.get_max_upload_mb()},
        "defaults": PipelineOptions().to_dict(),
        "mesh_bounds": {"depth": [6, 11], "density_trim_percent": [0, 25], "k_neighbors": [10, 60]},
        "note": note_celery,
    }
