"""
Surface Mesh Reconstruction Adapter.

Integrates Satyam's Poisson Surface Reconstruction pipeline (PointCloudToMesh)
into the Surface 3D Structural Inspection backend.

Converts oriented 3D point cloud coordinates (in millimeters) into a clean,
watertight manifold triangular mesh with surface normals and transferred vertex colors.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import os
import logging
import threading

logger = logging.getLogger(__name__)

# Mutex for C++ PoissonRecon library thread-safety across concurrent workers
_POISSON_LOCK = threading.Lock()

# Resolve path to PointCloudToMesh/backend
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_PCM_BACKEND = _REPO_ROOT / "PointCloudToMesh" / "backend"


def get_surface_mesh_depth(default: int = 8) -> int:
    """
    Reads Poisson octree depth from SURFACE_MESH_DEPTH environment variable.
    Defaults to 8 when unset or empty.

    Raises:
        ValueError: If SURFACE_MESH_DEPTH is not a valid positive integer.
    """
    val = os.environ.get("SURFACE_MESH_DEPTH")
    if val is None or not val.strip():
        return default
    try:
        parsed = int(val.strip())
        if parsed <= 0:
            raise ValueError(f"SURFACE_MESH_DEPTH must be a positive integer, got {parsed}")
        return parsed
    except ValueError as exc:
        raise ValueError(
            f"Invalid SURFACE_MESH_DEPTH '{val}'. Expected a positive integer (e.g. 6 to 10)."
        ) from exc


def _ensure_pcm_in_namespace():
    """
    Extends the backend namespace path to include PointCloudToMesh/backend.
    This enables direct imports of backend.geometry.poisson without modifying
    Satyam's code or creating module collision with the main backend package.
    """
    import backend
    pcm_path_str = str(_PCM_BACKEND.resolve())
    if _PCM_BACKEND.exists() and pcm_path_str not in backend.__path__:
        backend.__path__.append(pcm_path_str)


def prepare_cloud_for_poisson(
    source_ply: Path,
    cleaned_ply: Path,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
    normal_knn: int = 30,
) -> Dict[str, Any]:
    """
    Cleans a camera-frame point cloud and gives it camera-facing normals before Poisson.

    Fixes two problems found in testing:
    - Stray points (bad stereo matches) turned into spikes on the mesh (about 120 mm in a test
      with 1% outliers). Statistical outlier removal drops them first.
    - Poisson's own normal step orients normals by propagation with no camera reference, so
      normals ended up pointing away from the camera (99.9% in tests). Here every normal is
      oriented toward the camera at the origin, which is also much faster than propagation.

    Works in the app's viewer frame and in the camera frame, because the camera is at (0, 0, 0)
    in both. Satyam's code is not modified: when the PLY already has normals it only normalises them.
    """
    import numpy as np
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(source_ply))
    n_input = len(pcd.points)
    pcd.remove_non_finite_points()
    n_removed_outliers = 0
    if len(pcd.points) >= 1000:
        before = len(pcd.points)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
        n_removed_outliers = before - len(pcd.points)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=max(10, normal_knn)))
    pcd.orient_normals_towards_camera_location(np.zeros(3))
    if not o3d.io.write_point_cloud(str(cleaned_ply), pcd, write_ascii=False, compressed=False):
        raise IOError(f"Failed to write cleaned point cloud to {cleaned_ply}")
    return {"input_points": n_input, "kept_points": len(pcd.points), "outliers_removed": n_removed_outliers}


def reconstruct_surface_mesh(
    point_cloud_ply_path: Path,
    output_mesh_ply_path: Path,
    depth: Optional[int] = None,
    density_trim_percent: float = 5.0,
    k_neighbors: int = 30,
    scale: float = 1.1,
    linear_fit: bool = False,
    n_threads: int = 1,
    output_display_ply_path: Optional[Path] = None,
    max_display_triangles: int = 3_000_000,
    clean_cloud: bool = True,
) -> Dict[str, Any]:
    """
    Invokes Poisson Surface Reconstruction on an input PLY point cloud.

    Args:
        point_cloud_ply_path: Path to valid input PLY point cloud file.
        output_mesh_ply_path: Destination path for full-precision output PLY mesh.
        depth: Octree maximum depth for Poisson solver (default 8, valid 6-11).
        density_trim_percent: Percentile of lowest-density hull vertices to remove (default 5.0%).
        k_neighbors: Number of nearest neighbors for normal estimation if normals are missing.
        scale: Bounding box expansion ratio for solver stability.
        linear_fit: Whether to use linear interpolation for iso-surface extraction.
        output_display_ply_path: Optional path for decimated WebGL preview mesh.
        max_display_triangles: Maximum triangles threshold before decimating preview mesh.

    Returns:
        Dict containing reconstruction statistics (num_vertices, num_triangles, processing_time_sec, bounds, etc.).

    Raises:
        FileNotFoundError: If input PLY file does not exist.
        RuntimeError: If Open3D is unavailable or reconstruction fails.
        ValueError: If point cloud has fewer than 10 points.
    """
    _ensure_pcm_in_namespace()

    try:
        from backend.geometry.poisson import run_poisson_reconstruction
    except ImportError as exc:
        logger.error(f"Failed to import Poisson reconstruction module: {exc}")
        raise RuntimeError(
            f"Poisson reconstruction module is unavailable. Verify Open3D and SciPy are installed in backend/venv. Error: {exc}"
        ) from exc

    input_path = Path(point_cloud_ply_path)
    output_path = Path(output_mesh_ply_path)

    if depth is None:
        depth = get_surface_mesh_depth(default=8)

    if not input_path.exists():
        raise FileNotFoundError(f"Point cloud file not found: {input_path}")

    logger.info(
        f"Starting Poisson surface reconstruction: {input_path.name} -> {output_path.name} "
        f"(octree_depth={depth}, trim={density_trim_percent}%)"
    )

    # Remove stray points and give every point a camera-facing normal before Poisson
    # (fixes mesh spikes and inside-out normals found in testing).
    cleaned_path = output_path.with_name(output_path.stem + "_input_clean.ply")
    poisson_input = input_path
    clean_stats: Dict[str, Any] = {}
    if clean_cloud:
        clean_stats = prepare_cloud_for_poisson(input_path, cleaned_path)
        poisson_input = cleaned_path

    try:
        with _POISSON_LOCK:
            result = run_poisson_reconstruction(
                input_ply_path=poisson_input,
                output_ply_path=output_path,
                depth=depth,
                density_trim_percent=density_trim_percent,
                k_neighbors=k_neighbors,
                scale=scale,
                linear_fit=linear_fit,
                n_threads=n_threads,
                output_display_ply_path=output_display_ply_path,
                max_display_triangles=max_display_triangles,
            )
    finally:
        if clean_cloud and cleaned_path.exists():
            cleaned_path.unlink()
    result["cloud_cleaning"] = clean_stats

    logger.info(
        f"Surface mesh reconstruction complete: {result.get('num_vertices', 0):,} vertices, "
        f"{result.get('num_triangles', 0):,} triangles in {result.get('processing_time_sec', 0)}s"
    )

    return result
