"""
Depth-map ("grid") mesh builder.

WHY: one stereo pair is a 2.5D surface - every pixel has one depth. Joining neighbouring
pixels into triangles (and refusing to join across depth jumps) gives a mesh that keeps
sharp edges and real detail, runs in well under a second and needs very little memory.
Poisson (the other method) is smoother and watertight but invents surface where nothing
was seen. The user can pick either, or compare both side by side in the viewer.

Frame: viewer frame in millimetres, (x, -y, -z) of the camera frame, camera at the origin.
"""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict

import numpy as np


def choose_step(valid_pixels: int, target_vertices: int = 200_000) -> int:
    """Grid sub-sampling step so the mesh stays comfortable to stream to a browser (~6 MB PLY; the viewer recomputes normals)."""
    return max(1, int(math.ceil(math.sqrt(max(valid_pixels, 1) / target_vertices))))


def build_grid_mesh(
    disparity: np.ndarray,
    baseline_mm: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    left_bgr: np.ndarray,
    output_path: Path,
    step: int = 1,
    max_depth_jump: float = 0.03,
    min_disparity: float = 0.5,
    min_depth_mm: float = 50.0,
    max_depth_mm: float = 50000.0,
) -> Dict[str, Any]:
    """Triangulates a disparity map into ``output_path`` (binary PLY). Returns statistics."""
    import open3d as o3d

    t0 = time.time()
    d = disparity[::step, ::step].astype(np.float32)
    img = left_bgr[::step, ::step]
    h, w = d.shape
    u = np.arange(0, disparity.shape[1], step, dtype=np.float32)[:w]
    v = np.arange(0, disparity.shape[0], step, dtype=np.float32)[:h]

    with np.errstate(divide="ignore", invalid="ignore"):
        z = (fx * baseline_mm) / d
    valid = np.isfinite(d) & (d > min_disparity) & np.isfinite(z) & (z >= min_depth_mm) & (z <= max_depth_mm)
    if valid.sum() < 4:
        raise ValueError("Not enough valid depth pixels to build a mesh.")
    z = np.where(valid, z, np.nan)

    index = np.full((h, w), -1, dtype=np.int64)
    index[valid] = np.arange(int(valid.sum()))

    uu, vv = np.meshgrid(u, v)
    zv = z[valid]
    verts = np.stack(
        [(uu[valid] - cx) * zv / fx, -((vv[valid] - cy) * zv / fy), -zv], axis=1
    ).astype(np.float64)
    colors = img[valid][:, ::-1].astype(np.float64) / 255.0

    tl, tr = index[:-1, :-1], index[:-1, 1:]
    bl, br = index[1:, :-1], index[1:, 1:]
    zs = np.stack([z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]])
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN quads are expected and rejected below
        jump = (np.nanmax(zs, axis=0) - np.nanmin(zs, axis=0)) / np.nanmean(zs, axis=0)
    quad_ok = (tl >= 0) & (tr >= 0) & (bl >= 0) & (br >= 0) & (jump < max_depth_jump)

    a, b, c, e = tl[quad_ok], tr[quad_ok], bl[quad_ok], br[quad_ok]
    # Winding chosen so triangle normals face the camera (+z in viewer frame).
    triangles = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, e], 1)], axis=0)
    if len(triangles) == 0:
        raise ValueError("Depth map is too fragmented to triangulate (try a higher max_depth_jump).")

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(triangles.astype(np.int32))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    # Safety net: make sure normals look toward the camera at the origin.
    nrm, vtx = np.asarray(mesh.vertex_normals), np.asarray(mesh.vertices)
    if np.median(np.einsum("ij,ij->i", nrm, -vtx)) < 0:
        mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.triangles)[:, ::-1].copy())
        mesh.compute_vertex_normals()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output_path), mesh, write_ascii=False, write_vertex_normals=False, write_vertex_colors=True):
        raise IOError(f"Failed to write grid mesh to {output_path}")

    lo, hi = mesh.get_min_bound(), mesh.get_max_bound()
    return {
        "success": True,
        "method": "grid",
        "num_vertices": int(len(mesh.vertices)),
        "num_triangles": int(len(mesh.triangles)),
        "grid_step": int(step),
        "processing_time_sec": round(time.time() - t0, 2),
        "bounds": {"min": lo.round(3).tolist(), "max": hi.round(3).tolist(), "dimensions": (hi - lo).round(3).tolist()},
    }
