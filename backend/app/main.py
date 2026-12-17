"""
Surface 3D Structural Surface Inspection — FastAPI Backend Application.
"""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from .routes.inspections import router as inspections_router
from .routes.internal import router as internal_router
from .routes.cluster import router as cluster_router
from .routes.capabilities import router as capabilities_router
from .services.job_manager import job_manager
from .services.recovery_supervisor import recovery_supervisor
from . import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Startup: Acquire single-master advisory storage lock
    job_manager.acquire_storage_lock()

    # 2. Reconcile crash-safe outbox
    job_manager.reconcile_outbox_on_startup()

    # 3. Start recovery supervisor background task in celery mode
    supervisor_task = None
    if settings.get_execution_mode() == "celery":
        supervisor_task = asyncio.create_task(recovery_supervisor.run_loop())

    yield

    # 4. Shutdown: Cleanly stop supervisor task
    if supervisor_task:
        recovery_supervisor.stop()
        supervisor_task.cancel()
        try:
            await supervisor_task
        except asyncio.CancelledError:
            pass

    # 5. Release single-master advisory storage lock
    job_manager.release_storage_lock()


app = FastAPI(
    title="Surface Stereo Reconstruction API",
    description="Photogrammetry stereo reconstruction backend for 3D structural surface inspection.",
    version="2.0.0",
    lifespan=lifespan,
)

# Configure CORS strictly for development frontend origins + extra configured origins
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

for extra_origin in settings.get_cors_origins():
    if extra_origin not in origins:
        origins.append(extra_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(inspections_router)
app.include_router(internal_router)
app.include_router(cluster_router)
app.include_router(capabilities_router)


@app.get("/api/health", tags=["health"])
async def health_check():
    return {"status": "healthy"}


def _mount_web_ui() -> None:
    """
    Optionally serves the built React UI from this same process (single-URL deployment, no CORS).
    Enabled when SURFACE_STATIC_DIR points at an existing folder; otherwise "/" is a JSON banner.
    """
    static_dir = settings.get_static_dir()
    root = Path(static_dir) if static_dir else None
    if root and (root / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (root / full_path).resolve()
            if full_path and candidate.is_file() and str(candidate).startswith(str(root.resolve())):
                return FileResponse(candidate)
            return FileResponse(root / "index.html")
    else:
        @app.get("/", tags=["health"])
        async def root_banner():
            return {
                "service": "Surface 3D Stereo Reconstruction API",
                "status": "online",
                "version": "2.0.0",
                "docs_url": "/docs",
            }


_mount_web_ui()
