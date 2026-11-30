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
from .stereo import compute_stereo_sgbm, compute_stereo_sgbm_adaptive
from .stereo_quality import assess_stereo_quality, estimate_vertical_misalignment
from .calibration_check import check_calibration_consistency
from .converging import (
    depth_visualization,
    is_converging,
    reconstruct_converging,
    to_point_cloud_data,
    undistort_if_needed,
)
from .depth import reconstruct_3d_points
from .ply_writer import write_ply
from .mesh_reconstruction import reconstruct_surface_mesh
from .deviations import analyze_deviations, compute_surface_deviations, DeviationRegion
from .damage import detect_damage, DamageDetectionResult
from ..models.calibration import FullStereoRigCalibration, StereoCalibration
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
    stereo_quality: Optional[Dict[str, Any]] = None
    calibration_check: Optional[Dict[str, Any]] = None
    rig_mode: Optional[str] = None
    depth_mm_path: Optional[Path] = None
    xyz_path: Optional[Path] = None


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
        stereo_quality: Optional[Dict[str, Any]] = None,
        calibration_check: Optional[Dict[str, Any]] = None,
        rig_mode: Optional[str] = None,
    ):
        self.stereo_quality = stereo_quality
        self.calibration_check = calibration_check
        self.rig_mode = rig_mode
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


def run_pipeline_stages_0_to_3(
    job_dir: Path,
    left_image_path: Path,
    right_image_path: Path,
    calibration: StereoCalibration,
    on_step_change: Optional[ProgressCallback] = None,
) -> Stage0to3Result:
    """
    Executes Stages 0 to 3 of the stereo reconstruction pipeline synchronously:
    0. prepare: Decodes images, validates stereo dimensions, performs epipolar rectification.
    1. depth: Computes StereoSGBM sub-pixel disparity map and visualization.
    2. surface: Triangulates 3D physical coordinates, writes PLY point cloud, and reconstructs Poisson mesh.
    3. deviations: Fits robust reference plane and detects out-of-plane geometric deviation regions.

    Returns:
        Stage0to3Result containing all intermediate artifacts, metrics, and memory representations.
    """
    start_time = time.perf_counter()
    job_dir.mkdir(parents=True, exist_ok=True)

    def report(idx: int, step_id: str, status: str, msg: Optional[str] = None):
        if on_step_change:
            on_step_change(idx, step_id, status, msg)

    strict = os.environ.get("SURFACE_STEREO_STRICT", "1") != "0"
    rig_mode = "rectified"            # "rectified" (parallel rig) or "converging" (toed-in rig)
    calibration_check_dict: Optional[Dict[str, Any]] = None
    stereo_quality: Optional[Dict[str, Any]] = None
    converging_result = None
    rect_params = None
    K0 = K1 = R_rig = t_rig = None

    # ---------------------------------------------------------
    # Stage 0: prepare (Decode images, check calibration, rectify)
    # ---------------------------------------------------------
    report(0, "prepare", "active")
    try:
        left_img = cv2.imread(str(left_image_path))
        if left_img is None:
            raise ValueError(f"Unable to read or decode left image at '{left_image_path.name}'.")

        right_img = cv2.imread(str(right_image_path))
        if right_img is None:
            raise ValueError(f"Unable to read or decode right image at '{right_image_path.name}'.")

        calibration_warning: Optional[str] = None
        if isinstance(calibration, FullStereoRigCalibration):
            K0 = np.array(calibration.left_camera_matrix, float)
            K1 = np.array(calibration.right_camera_matrix, float)
            R_rig = np.array(calibration.rotation_matrix, float)
            t_rig = np.array(calibration.translation_vector, float)
            requested_mode = os.environ.get("SURFACE_RIG_MODE", "auto").lower()
            if requested_mode == "converging" or (requested_mode == "auto" and is_converging(R_rig)):
                rig_mode = "converging"

            # Does the stored calibration actually describe THESE images? (cameras moved or refocused
            # since calibration would otherwise give a silently wrong 3D model)
            if os.environ.get("SURFACE_CALIBRATION_CHECK", "1") != "0":
                gray_l = cv2.cvtColor(undistort_if_needed(left_img, K0, calibration.left_distortion_coefficients), cv2.COLOR_BGR2GRAY)
                gray_r = cv2.cvtColor(undistort_if_needed(right_img, K1, calibration.right_distortion_coefficients), cv2.COLOR_BGR2GRAY)
                cons = check_calibration_consistency(gray_l, gray_r, K0, K1, R_rig, t_rig)
                calibration_check_dict = cons.to_dict()
                (job_dir / "calibration_check.json").write_text(json.dumps(calibration_check_dict, indent=2), encoding="utf-8")
                if cons.verdict == "fail" and strict:
                    raise ValueError(cons.message)
                if cons.verdict in ("warn", "fail"):
                    calibration_warning = cons.message

        rect_left_path = job_dir / "rectified_left.png"
        rect_right_path = job_dir / "rectified_right.png"
        if rig_mode == "converging":
            # No parallel rectification for a toed-in rig; keep the (undistorted) originals for display.
            left_work = undistort_if_needed(left_img, K0, calibration.left_distortion_coefficients)
            right_work = undistort_if_needed(right_img, K1, calibration.right_distortion_coefficients)
            cv2.imwrite(str(rect_left_path), left_work)
            cv2.imwrite(str(rect_right_path), right_work)
            rectified_left_img = left_work
        else:
            rect_params = prepare_and_rectify(left_img, right_img, calibration)
            cv2.imwrite(str(rect_left_path), rect_params.rectified_left)
            cv2.imwrite(str(rect_right_path), rect_params.rectified_right)
            rectified_left_img = rect_params.rectified_left

        report(0, "prepare", "completed", calibration_warning)
    except Exception as e:
        err_msg = str(e)
        report(0, "prepare", "failed", err_msg)
        return Stage0to3Result(
            success=False,
            duration_sec=round(time.perf_counter() - start_time, 2),
            start_time=start_time,
            failure_message=err_msg,
            failed_stage_index=0,
            calibration_check=calibration_check_dict,
        )

    # ---------------------------------------------------------
    # Stage 1: depth (disparity for parallel rigs, plane-sweep depth for toed-in rigs)
    # ---------------------------------------------------------
    report(1, "depth", "active")
    try:
        depth_mm_file: Optional[Path] = None
        xyz_file: Optional[Path] = None
        if rig_mode == "converging":
            converging_result = reconstruct_converging(
                left_img, right_img,
                K0, calibration.left_distortion_coefficients,
                K1, calibration.right_distortion_coefficients,
                R_rig, t_rig,
                min_intensity=int(os.environ.get("SURFACE_MIN_INTENSITY", "30")),
            )
            fx_l, fy_l, cx_l, cy_l = float(K0[0, 0]), float(K0[1, 1]), float(K0[0, 2]), float(K0[1, 2])
            # Contract with the rest of the system (damage stage, distributed finalizer): "disparity.npy" holds
            # the disparity for a 1 mm baseline, d = fx * 1mm / Z, so that Z = fx * baseline / d still works.
            # The metric depth itself is in depth_mm.npy (millimetres, camera-0 frame).
            with np.errstate(invalid="ignore", divide="ignore"):
                disparity_float = np.where(np.isfinite(converging_result.depth_mm), fx_l * 1.0 / converging_result.depth_mm, np.nan).astype(np.float32)
            depth_mm_file = job_dir / "depth_mm.npy"
            xyz_file = job_dir / "xyz_cam0_mm.npy"
            np.save(str(depth_mm_file), converging_result.depth_mm)
            np.save(str(xyz_file), converging_result.xyz_mm)
            disparity_vis = depth_visualization(converging_result.depth_mm)
            stereo_quality = converging_result.quality_dict()
            intrinsics = {"fx": fx_l, "fy": fy_l, "cx": cx_l, "cy": cy_l, "baseline_mm": 1.0}
            stage1_message = " ".join(converging_result.messages) if converging_result.messages else None
            gate_fail = converging_result.verdict == "fail"
        else:
            # The search range is chosen from the image pair itself (fixes close-range photos whose
            # disparity exceeds the old fixed 128 px range). Invalid pixels are -1.
            disparity_float, disparity_vis, stereo_info = compute_stereo_sgbm_adaptive(
                rect_params.rectified_left,
                rect_params.rectified_right,
                fx_px=rect_params.fx,
                baseline_mm=rect_params.baseline_mm,
                min_depth_mm=float(os.environ.get("SURFACE_MIN_DEPTH_MM", "300")),
                max_depth_mm=float(os.environ.get("SURFACE_MAX_DEPTH_MM", "50000")),
            )
            quality = assess_stereo_quality(
                rect_params.rectified_left,
                disparity_float,
                estimate_vertical_misalignment(stereo_info.matches, disparity_float.shape[1]),
                stereo_info.disparity_range_full_res,
            )
            stereo_quality = quality.to_dict()
            stereo_quality["mode"] = "rectified_sgbm"
            intrinsics = {
                "fx": rect_params.fx,
                "fy": rect_params.fy,
                "cx": rect_params.cx,
                "cy": rect_params.cy,
                "baseline_mm": rect_params.baseline_mm,
            }
            stage1_message = " ".join(quality.messages) if quality.messages else None
            gate_fail = quality.verdict == "fail"

        disp_npy_path = job_dir / "disparity.npy"
        disp_vis_path = job_dir / "disparity_vis.png"
        np.save(str(disp_npy_path), disparity_float)
        cv2.imwrite(str(disp_vis_path), disparity_vis)

        # Quality gate: wrong depth is worse than no depth, so reject unusable pairs with a clear message.
        stereo_quality["rig_mode"] = rig_mode
        (job_dir / "stereo_quality.json").write_text(json.dumps(stereo_quality, indent=2), encoding="utf-8")
        if gate_fail and strict:
            raise ValueError("Stereo quality check failed: " + (stage1_message or "unusable pair."))

        report(1, "depth", "completed", stage1_message)
    except Exception as e:
        err_msg = str(e)
        report(1, "depth", "failed", err_msg)
        return Stage0to3Result(
            success=False,
            duration_sec=round(time.perf_counter() - start_time, 2),
            start_time=start_time,
            failure_message=err_msg,
            failed_stage_index=1,
            stereo_quality=stereo_quality,
            calibration_check=calibration_check_dict,
            rig_mode=rig_mode,
        )

    # ---------------------------------------------------------
    # Stage 2: surface (Depth triangulation & PLY export)
    # ---------------------------------------------------------
    report(2, "surface", "active")
    try:
        if converging_result is not None:
            pt_cloud = to_point_cloud_data(converging_result, rectified_left_img)
        else:
            # For very large images, subsample slightly to keep browser rendering responsive
            h, w = disparity_float.shape[:2]
            step = 1
            if (w * h) > (1920 * 1080):
                step = 2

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

        # Run Poisson Surface Reconstruction (from PointCloudToMesh)
        mesh_path: Optional[Path] = None
        triangle_count: Optional[int] = None
        mesh_status: str = "unavailable"
        mesh_error: Optional[str] = None

        if pt_cloud.valid_count >= 10:
            mesh_ply_path = job_dir / "mesh.ply"
            try:
                mesh_res = reconstruct_surface_mesh(
                    point_cloud_ply_path=ply_path,
                    output_mesh_ply_path=mesh_ply_path,
                    depth=None,
                    density_trim_percent=5.0,
                )
                if mesh_ply_path.exists() and mesh_ply_path.stat().st_size > 0:
                    mesh_path = mesh_ply_path
                    triangle_count = mesh_res.get("num_triangles")
                    mesh_status = "completed"
                else:
                    mesh_status = "failed"
                    mesh_error = "Poisson reconstruction produced an empty mesh."
            except Exception as mesh_err:
                import logging
                logging.getLogger(__name__).warning(f"Surface mesh reconstruction failed: {mesh_err}")
                mesh_status = "failed"
                mesh_error = str(mesh_err)
        else:
            mesh_status = "unavailable"
            mesh_error = f"Point cloud contains only {pt_cloud.valid_count} points (minimum 10 required for mesh reconstruction)."

        report(2, "surface", "completed")
    except Exception as e:
        err_msg = str(e)
        report(2, "surface", "failed", err_msg)
        return Stage0to3Result(
            success=False,
            duration_sec=round(time.perf_counter() - start_time, 2),
            start_time=start_time,
            failure_message=err_msg,
            failed_stage_index=2,
            stereo_quality=stereo_quality,
            calibration_check=calibration_check_dict,
            rig_mode=rig_mode,
        )

    # ---------------------------------------------------------
    # Stage 3: deviations (Dense geometric deviation analysis)
    # ---------------------------------------------------------
    report(3, "deviations", "active")
    dev_k = float(os.environ.get("SURFACE_DEV_K", "3.0"))
    dev_min_mm = float(os.environ.get("SURFACE_DEV_MIN_MM", "5.0"))
    dev_min_area_px = int(os.environ.get("SURFACE_DEV_MIN_AREA_PX", "200"))

    try:
        if converging_result is not None:
            # Metric depth grid (mm, camera-0 frame) straight from the plane-sweep reconstruction.
            dev_res = analyze_deviations(
                depth_grid_mm=converging_result.depth_mm,
                fx=intrinsics["fx"],
                fy=intrinsics["fy"],
                cx=intrinsics["cx"],
                cy=intrinsics["cy"],
                left_bgr=rectified_left_img,
                k=dev_k,
                min_mm=dev_min_mm,
                min_area_px=dev_min_area_px,
            )
        else:
            dev_res = analyze_deviations(
                disparity=disparity_float,
                baseline_mm=rect_params.baseline_mm,
                fx=rect_params.fx,
                fy=rect_params.fy,
                cx=rect_params.cx,
                cy=rect_params.cy,
                left_bgr=rect_params.rectified_left,
                k=dev_k,
                min_mm=dev_min_mm,
                min_area_px=dev_min_area_px,
            )

        dev_map_file = job_dir / "deviation_map.npy"
        dev_heatmap_file = job_dir / "deviation_heatmap.png"
        deviations_json_file = job_dir / "deviations.json"

        np.save(str(dev_map_file), dev_res.deviation_map)
        cv2.imwrite(str(dev_heatmap_file), dev_res.heatmap_bgr)
        with open(deviations_json_file, "w", encoding="utf-8") as f:
            json.dump({
                "summary": dev_res.summary,
                "regions": [dict(r) for r in dev_res.regions],
            }, f, indent=2)

        report(3, "deviations", "completed")
    except Exception as e:
        err_msg = str(e)
        report(3, "deviations", "failed", err_msg)
        return Stage0to3Result(
            success=False,
            duration_sec=round(time.perf_counter() - start_time, 2),
            start_time=start_time,
            failure_message=err_msg,
            failed_stage_index=3,
            stereo_quality=stereo_quality,
            calibration_check=calibration_check_dict,
            rig_mode=rig_mode,
        )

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
        deviation_summary=dev_res.summary,
        deviation_regions=dev_res.regions,
        rectified_left=rectified_left_img,
        disparity=disparity_float,
        intrinsics=intrinsics,
        stereo_quality=stereo_quality,
        calibration_check=calibration_check_dict,
        rig_mode=rig_mode,
        depth_mm_path=depth_mm_file,
        xyz_path=xyz_file,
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
        stereo_quality=stage_0_3_result.stereo_quality,
        calibration_check=stage_0_3_result.calibration_check,
        rig_mode=stage_0_3_result.rig_mode,
    )


def run_pipeline(
    job_dir: Path,
    left_image_path: Path,
    right_image_path: Path,
    calibration: StereoCalibration,
    on_step_change: Optional[ProgressCallback] = None,
) -> PipelineExecutionResult:
    """
    Executes the stereo processing pipeline synchronously end-to-end (Stages 0 to 5).
    Retained as the public entry point preserving existing local execution behavior.
    """
    stage_0_3 = run_pipeline_stages_0_to_3(
        job_dir=job_dir,
        left_image_path=left_image_path,
        right_image_path=right_image_path,
        calibration=calibration,
        on_step_change=on_step_change,
    )
    if not stage_0_3.success:
        return PipelineExecutionResult(
            success=False,
            duration_sec=stage_0_3.duration_sec,
            failure_message=stage_0_3.failure_message,
            failed_stage_index=stage_0_3.failed_stage_index,
            stereo_quality=stage_0_3.stereo_quality,
            calibration_check=stage_0_3.calibration_check,
            rig_mode=stage_0_3.rig_mode,
        )

    # ---------------------------------------------------------
    # Stage 4: damage (Visual crack classification & finding correlation)
    # ---------------------------------------------------------
    def report(idx: int, step_id: str, status: str, msg: Optional[str] = None):
        if on_step_change:
            on_step_change(idx, step_id, status, msg)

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

    # ---------------------------------------------------------
    # Stage 5: results (Wrap-up)
    # ---------------------------------------------------------
    return run_pipeline_stage_5(
        job_dir=job_dir,
        stage_0_3_result=stage_0_3,
        damage_result=damage_res,
        on_step_change=on_step_change,
    )
