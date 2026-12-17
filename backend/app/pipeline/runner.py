"""
Stereo-to-3D Reconstruction Pipeline Runner.

Orchestrates sequential pipeline stages:
0. prepare: Decode images, verify stereo resolution, align epipolar perspectives.
1. depth: Compute StereoSGBM sub-pixel disparity map and visualization.
2. surface: Triangulate 3D physical coordinates and export PLY point cloud.
3. deviations: Real measurement placeholder (milestone 1: zero fabricated deviations).
4. damage: Anomaly classification placeholder (milestone 1: zero fabricated findings).
5. results: Finalize artifact manifest and timing metadata.

Reports authentic progress and explicit errors without simulated timers.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Dict, Any, List
import os
import time
import json
import cv2
import numpy as np

from .calibration_parser import parse_calibration
from .rectification import prepare_and_rectify
from .matchers import compute_disparity
from .options import PipelineOptions
from .grid_mesh import build_grid_mesh, choose_step
from .analysis import surface_findings
from .depth import reconstruct_3d_points
from .ply_writer import write_ply
from .mesh_reconstruction import reconstruct_surface_mesh
from .deviations import analyze_deviations, compute_surface_deviations, DeviationRegion
from .damage import detect_damage, DamageDetectionResult
from ..models.calibration import StereoCalibration
from ..models.inspection import Finding


ProgressCallback = Callable[[int, str, str, Optional[str]], None]


@dataclass
class Stage0to3Result:
    """
    Partial execution result containing all outputs and metadata from Stages 0 to 3.
    Enables distributed Stage 4 execution without repeating Stages 0-3.
    """
    success: bool
    duration_sec: float
    start_time: float
    failure_message: Optional[str] = None
    failed_stage_index: Optional[int] = None
    point_count: int = 0
    point_cloud_path: Optional[Path] = None
    mesh_path: Optional[Path] = None
    triangle_count: Optional[int] = None
    mesh_status: Optional[str] = None
    mesh_error: Optional[str] = None
    disparity_path: Optional[Path] = None
    disparity_vis_path: Optional[Path] = None
    rectified_left_path: Optional[Path] = None
    rectified_right_path: Optional[Path] = None
    deviation_map_path: Optional[Path] = None
    deviation_heatmap_path: Optional[Path] = None
    deviations_json_path: Optional[Path] = None
    deviation_regions: List[Any] = field(default_factory=list)
    deviation_summary: Optional[Dict[str, Any]] = None
    rectified_left: Optional[np.ndarray] = None
    disparity: Optional[np.ndarray] = None
    intrinsics: Optional[Dict[str, float]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


class PipelineExecutionResult:
    def __init__(
        self,
        success: bool,
        point_count: int = 0,
        point_cloud_path: Optional[Path] = None,
        mesh_path: Optional[Path] = None,
        triangle_count: Optional[int] = None,
        mesh_status: Optional[str] = None,
        mesh_error: Optional[str] = None,
        disparity_path: Optional[Path] = None,
        disparity_vis_path: Optional[Path] = None,
        rectified_left_path: Optional[Path] = None,
        rectified_right_path: Optional[Path] = None,
        deviation_map_path: Optional[Path] = None,
        deviation_heatmap_path: Optional[Path] = None,
        deviation_regions: Optional[list] = None,
        deviation_summary: Optional[Dict[str, Any]] = None,
        findings: Optional[List[Finding]] = None,
        classifier_status: Optional[str] = None,
        classifier_error: Optional[str] = None,
        duration_sec: float = 0.0,
        failure_message: Optional[str] = None,
        failed_stage_index: Optional[int] = None,
        deviation_stats: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.meta = meta or {}
        self.success = success
        self.point_count = point_count
        self.point_cloud_path = point_cloud_path
        self.mesh_path = mesh_path
        self.triangle_count = triangle_count
        self.mesh_status = mesh_status
        self.mesh_error = mesh_error
        self.disparity_path = disparity_path
        self.disparity_vis_path = disparity_vis_path
        self.rectified_left_path = rectified_left_path
        self.rectified_right_path = rectified_right_path
        self.deviation_map_path = deviation_map_path
        self.deviation_heatmap_path = deviation_heatmap_path
        self.deviation_regions = deviation_regions or []
        self.deviation_summary = deviation_summary if deviation_summary is not None else deviation_stats
        self.deviation_stats = self.deviation_summary
        self.findings = findings or []
        self.classifier_status = classifier_status
        self.classifier_error = classifier_error
        self.duration_sec = duration_sec
        self.failure_message = failure_message
        self.failed_stage_index = failed_stage_index


def _downscale_pair(left, right, params, max_side):
    """
    Shrinks the rectified pair so its longest side is <= max_side, and rescales the camera
    parameters to match. WHY: SGBM memory grows with width x height x disparities; a 3000 px
    wide photo would need several GB. Baseline is a physical length, so it is unchanged.
    """
    h, w = left.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return left, right, params, 1.0
    s = max_side / float(max(h, w))
    size = (max(1, int(round(w * s))), max(1, int(round(h * s))))
    left = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
    right = cv2.resize(right, size, interpolation=cv2.INTER_AREA)
    drange = params.disparity_range
    params = params._replace(
        rectified_left=left, rectified_right=right,
        fx=params.fx * s, fy=params.fy * s, cx=params.cx * s, cy=params.cy * s,
        doffs=params.doffs * s,
        disparity_range=(drange[0] * s, drange[1] * s) if drange else None,
    )
    return left, right, params, s


def run_pipeline_stages_0_to_3(
    job_dir: Path,
    left_image_path: Path,
    right_image_path: Path,
    calibration: StereoCalibration,
    on_step_change: Optional[ProgressCallback] = None,
    options: Optional[PipelineOptions] = None,
) -> Stage0to3Result:
    """
    Executes Stages 0 to 3 of the stereo reconstruction pipeline synchronously:
    0. prepare: decode, validate, rectify and (if large) down-scale the pair.
    1. depth: disparity with the selected matcher (SGBM or RAFT-Stereo).
    2. surface: point cloud + mesh (Poisson or depth-grid).
    3. deviations: reference-plane deviation analysis - only for the 'surface'/'crack' profiles.

    ``options`` defaults to the legacy behaviour so existing callers keep working.
    Writes ``stage_meta.json`` (honest, measured facts about the run) next to the artifacts.
    """
    options = options or PipelineOptions.legacy_defaults()
    start_time = time.perf_counter()
    job_dir.mkdir(parents=True, exist_ok=True)
    timings: Dict[str, float] = {}

    def report(idx: int, step_id: str, status: str, msg: Optional[str] = None):
        if on_step_change:
            on_step_change(idx, step_id, status, msg)

    def fail(idx: int, step_id: str, exc: Exception) -> Stage0to3Result:
        report(idx, step_id, "failed", str(exc))
        return Stage0to3Result(
            success=False,
            duration_sec=round(time.perf_counter() - start_time, 2),
            start_time=start_time,
            failure_message=str(exc),
            failed_stage_index=idx,
        )

    # ---------------------------------------------------------
    # Stage 0: prepare (Decode images, verify resolution, rectify)
    # ---------------------------------------------------------
    report(0, "prepare", "active")
    t0 = time.perf_counter()
    try:
        left_img = cv2.imread(str(left_image_path))
        if left_img is None:
            raise ValueError(f"Unable to read or decode left image at '{left_image_path.name}'.")
        right_img = cv2.imread(str(right_image_path))
        if right_img is None:
            raise ValueError(f"Unable to read or decode right image at '{right_image_path.name}'.")

        original_size = [int(left_img.shape[1]), int(left_img.shape[0])]
        rect_params = prepare_and_rectify(left_img, right_img, calibration)
        _, _, rect_params, scale = _downscale_pair(
            rect_params.rectified_left, rect_params.rectified_right, rect_params, options.max_image_side
        )

        rect_left_path = job_dir / "rectified_left.png"
        rect_right_path = job_dir / "rectified_right.png"
        cv2.imwrite(str(rect_left_path), rect_params.rectified_left)
        cv2.imwrite(str(rect_right_path), rect_params.rectified_right)
        timings["prepare"] = round(time.perf_counter() - t0, 3)
        report(0, "prepare", "completed")
    except Exception as e:
        return fail(0, "prepare", e)

    # ---------------------------------------------------------
    # Stage 1: depth (disparity with the selected matcher)
    # ---------------------------------------------------------
    report(1, "depth", "active")
    t0 = time.perf_counter()
    try:
        raw_disparity, disparity_vis, matcher_info = compute_disparity(
            options.matcher,
            rect_params.rectified_left,
            rect_params.rectified_right,
            max_disparity=options.max_disparity,
            disparity_range=rect_params.disparity_range,
            raft_iterations=options.raft_iterations,
            max_image_side=options.max_image_side,
        )
        # Triangulation uses Z = f*B/(d + doffs). Store the corrected disparity so every later
        # stage (and every worker) can use the simple Z = f*B/d.
        doffs = float(rect_params.doffs or 0.0)
        finite_pos = np.isfinite(raw_disparity) & (raw_disparity > 0)
        disparity_float = np.where(finite_pos, raw_disparity + doffs, raw_disparity).astype(np.float32)

        disp_npy_path = job_dir / "disparity.npy"
        disp_vis_path = job_dir / "disparity_vis.png"
        np.save(str(disp_npy_path), disparity_float)
        cv2.imwrite(str(disp_vis_path), disparity_vis)
        timings["depth"] = round(time.perf_counter() - t0, 3)
        report(1, "depth", "completed")
    except Exception as e:
        return fail(1, "depth", e)

    # ---------------------------------------------------------
    # Stage 2: surface (triangulation, PLY point cloud, mesh)
    # ---------------------------------------------------------
    report(2, "surface", "active")
    t0 = time.perf_counter()
    mesh_path: Optional[Path] = None
    triangle_count: Optional[int] = None
    mesh_status: str = "unavailable"
    mesh_error: Optional[str] = None
    mesh_stats: Dict[str, Any] = {}
    try:
        h, w = disparity_float.shape[:2]
        step = 2 if (w * h) > (1920 * 1080) else 1

        pt_cloud = reconstruct_3d_points(
            disparity=disparity_float,
            baseline_mm=rect_params.baseline_mm,
            fx=rect_params.fx,
            fy=rect_params.fy,
            cx=rect_params.cx,
            cy=rect_params.cy,
            left_bgr_img=rect_params.rectified_left,
            min_disparity=0.5,
            subsample_step=step,
        )
        ply_path = job_dir / "pointcloud.ply"
        write_ply(ply_path, pt_cloud.points, pt_cloud.colors, binary=True)

        if pt_cloud.valid_count >= 10:
            mesh_ply_path = job_dir / "mesh.ply"
            mo = options.mesh
            try:
                if mo.method == "grid":
                    mesh_stats = build_grid_mesh(
                        disparity=disparity_float,
                        baseline_mm=rect_params.baseline_mm,
                        fx=rect_params.fx, fy=rect_params.fy, cx=rect_params.cx, cy=rect_params.cy,
                        left_bgr=rect_params.rectified_left,
                        output_path=mesh_ply_path,
                        step=choose_step(pt_cloud.valid_count),
                        max_depth_jump=mo.max_depth_jump,
                    )
                else:
                    mesh_stats = reconstruct_surface_mesh(
                        point_cloud_ply_path=ply_path,
                        output_mesh_ply_path=mesh_ply_path,
                        depth=mo.depth,
                        density_trim_percent=mo.density_trim_percent,
                        k_neighbors=mo.k_neighbors,
                        # Stereo clouds are single-view: orient normals toward the camera (origin).
                        camera_location=(0.0, 0.0, 0.0),
                        max_points=mo.max_points,
                    )
                if mesh_ply_path.exists() and mesh_ply_path.stat().st_size > 0:
                    mesh_path = mesh_ply_path
                    triangle_count = mesh_stats.get("num_triangles")
                    mesh_status = "completed"
                else:
                    mesh_status = "failed"
                    mesh_error = "Mesh reconstruction produced an empty mesh."
            except Exception as mesh_err:
                import logging
                logging.getLogger(__name__).warning(f"Surface mesh reconstruction failed: {mesh_err}")
                mesh_status = "failed"
                mesh_error = str(mesh_err)
        else:
            mesh_error = f"Point cloud contains only {pt_cloud.valid_count} points (minimum 10 required for mesh reconstruction)."

        timings["surface"] = round(time.perf_counter() - t0, 3)
        report(2, "surface", "completed")
    except Exception as e:
        return fail(2, "surface", e)

    # ---------------------------------------------------------
    # Stage 3: deviations (only for the 'surface' and 'crack' profiles)
    # ---------------------------------------------------------
    dev_map_file = dev_heatmap_file = deviations_json_file = None
    dev_summary: Optional[Dict[str, Any]] = None
    dev_regions: List[Any] = []
    if options.run_deviations:
        report(3, "deviations", "active")
        t0 = time.perf_counter()
        try:
            dev_res = analyze_deviations(
                disparity=disparity_float,
                baseline_mm=rect_params.baseline_mm,
                fx=rect_params.fx, fy=rect_params.fy, cx=rect_params.cx, cy=rect_params.cy,
                left_bgr=rect_params.rectified_left,
                k=float(os.environ.get("SURFACE_DEV_K", "3.0")),
                min_mm=float(os.environ.get("SURFACE_DEV_MIN_MM", "5.0")),
                min_area_px=int(os.environ.get("SURFACE_DEV_MIN_AREA_PX", "200")),
            )
            dev_map_file = job_dir / "deviation_map.npy"
            dev_heatmap_file = job_dir / "deviation_heatmap.png"
            deviations_json_file = job_dir / "deviations.json"
            np.save(str(dev_map_file), dev_res.deviation_map)
            cv2.imwrite(str(dev_heatmap_file), dev_res.heatmap_bgr)
            with open(deviations_json_file, "w", encoding="utf-8") as f:
                json.dump({"summary": dev_res.summary, "regions": [dict(r) for r in dev_res.regions]}, f, indent=2)
            dev_summary, dev_regions = dev_res.summary, dev_res.regions
            timings["deviations"] = round(time.perf_counter() - t0, 3)
            report(3, "deviations", "completed")
        except Exception as e:
            return fail(3, "deviations", e)
    else:
        report(3, "deviations", "skipped", "Not requested for this analysis profile.")

    intrinsics = {
        "fx": rect_params.fx, "fy": rect_params.fy, "cx": rect_params.cx, "cy": rect_params.cy,
        "baseline_mm": rect_params.baseline_mm,
    }

    # Honest, measured run facts. The master reads this to fill the API response, so it works
    # identically for local runs and for workers on other machines.
    pts = pt_cloud.points
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    meta: Dict[str, Any] = {
        "units": "mm",
        "matcher": options.matcher,
        "matcher_info": matcher_info,
        "analysis_profile": options.profile,
        "point_count": int(pt_cloud.valid_count),
        "triangle_count": triangle_count,
        "mesh_status": mesh_status,
        "mesh_error": mesh_error,
        "mesh_method": options.mesh.method,
        "mesh_params": options.mesh.__dict__,
        "mesh_stats": {k: v for k, v in mesh_stats.items() if k in ("num_vertices", "num_triangles", "is_watertight", "grid_step", "processing_time_sec")},
        "original_size_px": original_size,
        "working_size_px": [int(rect_params.rectified_left.shape[1]), int(rect_params.rectified_left.shape[0])],
        "image_scale": round(scale, 5),
        "baseline_mm": round(rect_params.baseline_mm, 4),
        "focal_length_px": round(rect_params.fx, 3),
        "intrinsics": {k: float(v) for k, v in intrinsics.items()},
        "doffs_px": round(doffs, 4),
        "depth_mm": {"min": round(pt_cloud.depth_min_mm, 1), "median": round(pt_cloud.depth_median_mm, 1), "max": round(pt_cloud.depth_max_mm, 1)},
        "bounds_mm": {"min": lo.round(2).tolist(), "max": hi.round(2).tolist(), "size": (hi - lo).round(2).tolist()},
        "stage_seconds": timings,
    }
    with open(job_dir / "stage_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return Stage0to3Result(
        success=True,
        duration_sec=round(time.perf_counter() - start_time, 2),
        start_time=start_time,
        point_count=pt_cloud.valid_count,
        point_cloud_path=ply_path,
        mesh_path=mesh_path,
        triangle_count=triangle_count,
        mesh_status=mesh_status,
        mesh_error=mesh_error,
        disparity_path=disp_npy_path,
        disparity_vis_path=disp_vis_path,
        rectified_left_path=rect_left_path,
        rectified_right_path=rect_right_path,
        deviation_map_path=dev_map_file,
        deviation_heatmap_path=dev_heatmap_file,
        deviations_json_path=deviations_json_file,
        deviation_summary=dev_summary,
        deviation_regions=dev_regions,
        rectified_left=rect_params.rectified_left,
        disparity=disparity_float,
        intrinsics=intrinsics,
        meta=meta,
    )


def run_pipeline_stage_5(
    job_dir: Path,
    stage_0_3_result: Stage0to3Result,
    damage_result: DamageDetectionResult,
    on_step_change: Optional[ProgressCallback] = None,
) -> PipelineExecutionResult:
    """
    Executes Stage 5 (results wrap-up) packaging timing metadata, findings,
    and artifact references into a complete PipelineExecutionResult.
    """
    def report(idx: int, step_id: str, status: str, msg: Optional[str] = None):
        if on_step_change:
            on_step_change(idx, step_id, status, msg)

    # ---------------------------------------------------------
    # Stage 5: results (Wrap-up)
    # ---------------------------------------------------------
    report(5, "results", "active")
    duration = round(time.perf_counter() - stage_0_3_result.start_time, 2)
    report(5, "results", "completed")

    return PipelineExecutionResult(
        success=True,
        point_count=stage_0_3_result.point_count,
        point_cloud_path=stage_0_3_result.point_cloud_path,
        mesh_path=stage_0_3_result.mesh_path,
        triangle_count=stage_0_3_result.triangle_count,
        mesh_status=stage_0_3_result.mesh_status,
        mesh_error=stage_0_3_result.mesh_error,
        disparity_path=stage_0_3_result.disparity_path,
        disparity_vis_path=stage_0_3_result.disparity_vis_path,
        rectified_left_path=stage_0_3_result.rectified_left_path,
        rectified_right_path=stage_0_3_result.rectified_right_path,
        deviation_map_path=stage_0_3_result.deviation_map_path,
        deviation_heatmap_path=stage_0_3_result.deviation_heatmap_path,
        deviation_regions=stage_0_3_result.deviation_regions,
        deviation_summary=stage_0_3_result.deviation_summary,
        findings=damage_result.findings,
        classifier_status=damage_result.classifier_status,
        classifier_error=damage_result.classifier_error,
        duration_sec=duration,
        meta=stage_0_3_result.meta,
    )


def run_pipeline(
    job_dir: Path,
    left_image_path: Path,
    right_image_path: Path,
    calibration: StereoCalibration,
    on_step_change: Optional[ProgressCallback] = None,
    options: Optional[PipelineOptions] = None,
) -> PipelineExecutionResult:
    """
    Executes the stereo processing pipeline synchronously end-to-end (Stages 0 to 5).
    Retained as the public entry point preserving existing local execution behavior;
    without ``options`` it behaves exactly as before (SGBM + deviations + crack detection).
    """
    options = options or PipelineOptions.legacy_defaults()
    stage_0_3 = run_pipeline_stages_0_to_3(
        job_dir=job_dir,
        left_image_path=left_image_path,
        right_image_path=right_image_path,
        calibration=calibration,
        on_step_change=on_step_change,
        options=options,
    )
    if not stage_0_3.success:
        return PipelineExecutionResult(
            success=False,
            duration_sec=stage_0_3.duration_sec,
            failure_message=stage_0_3.failure_message,
            failed_stage_index=stage_0_3.failed_stage_index,
        )

    def report(idx: int, step_id: str, status: str, msg: Optional[str] = None):
        if on_step_change:
            on_step_change(idx, step_id, status, msg)

    # ---------------------------------------------------------
    # Stage 4: damage / findings - depends on the analysis profile
    # ---------------------------------------------------------
    if options.run_damage:
        report(4, "damage", "active")
        tile_size = int(os.environ.get("SURFACE_TILE_SIZE", "256"))
        crack_threshold = float(os.environ.get("SURFACE_CRACK_THRESHOLD", "0.5"))
        try:
            damage_res = detect_damage(
                rectified_left_bgr=stage_0_3.rectified_left,
                deviation_regions=stage_0_3.deviation_regions,
                disparity=stage_0_3.disparity,
                intrinsics=stage_0_3.intrinsics,
                tile=tile_size,
                threshold=crack_threshold,
                job_dir=job_dir,
            )
            report(4, "damage", "completed")
        except Exception as e:
            err_msg = str(e)
            report(4, "damage", "failed", err_msg)
            return PipelineExecutionResult(
                success=False,
                duration_sec=round(time.perf_counter() - stage_0_3.start_time, 2),
                failure_message=err_msg,
                failed_stage_index=4,
            )
    else:
        report(4, "damage", "skipped", "Crack classification not requested for this analysis profile.")
        if options.run_deviations:
            damage_res = surface_findings(stage_0_3.deviation_regions, stage_0_3.rectified_left, job_dir)
        else:
            damage_res = DamageDetectionResult(findings=[], classifier_status=None)

    # ---------------------------------------------------------
    # Stage 5: results (Wrap-up)
    # ---------------------------------------------------------
    return run_pipeline_stage_5(
        job_dir=job_dir,
        stage_0_3_result=stage_0_3,
        damage_result=damage_res,
        on_step_change=on_step_change,
    )
