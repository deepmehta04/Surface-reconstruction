"""GET /api/capabilities - tells the UI what THIS node can do, so it never offers a dead option."""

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


@router.get("/capabilities")
async def capabilities():
    clf = _classifier_status()
    in_celery = settings.get_execution_mode() == "celery"
    note_celery = "Availability is checked on the worker that runs the job." if in_celery else None
    return {
        "version": APP_VERSION,
        "execution_mode": settings.get_execution_mode(),
        "matchers": matcher_status(),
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
