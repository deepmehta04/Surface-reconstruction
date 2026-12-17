"""
Geometry export (mesh -> PLY / OBJ / STL / GLB, point cloud -> PLY / XYZ).

Files are built once and cached in ``<job>/exports``; they are regenerated when the source
(mesh.ply / pointcloud.ply) is newer. Units stay millimetres, viewer frame (see depth.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

MESH_FORMATS = ("ply", "obj", "stl", "glb")
POINTCLOUD_FORMATS = ("ply", "xyz")
_MIME: Dict[str, str] = {
    "ply": "application/octet-stream",
    "obj": "text/plain",
    "stl": "model/stl",
    "glb": "model/gltf-binary",
    "xyz": "text/plain",
}


def media_type(fmt: str) -> str:
    return _MIME.get(fmt, "application/octet-stream")


def export_geometry(job_dir: Path, what: str, fmt: str) -> Path:
    """Returns the path of the exported file, creating/refreshing it as needed."""
    import open3d as o3d

    fmt = fmt.lower()
    if what == "mesh":
        if fmt not in MESH_FORMATS:
            raise ValueError(f"Mesh format must be one of {MESH_FORMATS}.")
        source = job_dir / "mesh.ply"
    elif what == "pointcloud":
        if fmt not in POINTCLOUD_FORMATS:
            raise ValueError(f"Point-cloud format must be one of {POINTCLOUD_FORMATS}.")
        source = job_dir / "pointcloud.ply"
    else:
        raise ValueError("'what' must be 'mesh' or 'pointcloud'.")
    if not source.is_file():
        raise FileNotFoundError(f"No {what} is available for this job.")
    if fmt == "ply":
        return source

    out_dir = job_dir / "exports"
    out_dir.mkdir(exist_ok=True)
    target = out_dir / f"{what}.{fmt}"
    if target.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
        return target

    if what == "mesh":
        mesh = o3d.io.read_triangle_mesh(str(source))
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()  # required by the STL writer
        ok = o3d.io.write_triangle_mesh(str(target), mesh, write_vertex_normals=True, write_vertex_colors=True)
    else:
        pcd = o3d.io.read_point_cloud(str(source))
        ok = o3d.io.write_point_cloud(str(target), pcd)
    if not ok or not target.is_file():
        raise IOError(f"Export to {fmt.upper()} failed.")
    return target
