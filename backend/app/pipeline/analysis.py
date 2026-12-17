"""
Domain-neutral surface findings.

The "surface" analysis profile measures how far the reconstructed surface departs from a
fitted reference plane (a wall, floor, panel, tabletop ...) and reports each region as a
``surface_irregularity``. It makes NO claim about the cause - no classifier is involved -
so it works for any planar-ish subject, not only concrete cracks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from ..models.inspection import Finding
from .damage import DamageDetectionResult, normalize_deviation_regions, save_finding_crops, sort_findings


def surface_findings(
    deviation_regions: List[Any],
    rectified_left_bgr: Optional[np.ndarray] = None,
    job_dir: Optional[Path] = None,
    inspection_id: Optional[str] = None,
) -> DamageDetectionResult:
    findings: List[Finding] = []
    for reg in normalize_deviation_regions(deviation_regions):
        bbox = reg.get("bbox_px") or {"x": reg.get("x", 0), "y": reg.get("y", 0),
                                      "width": reg.get("width", 0), "height": reg.get("height", 0)}
        c3d = reg.get("centroid_3d_viewer")
        sign = reg.get("sign", "anomaly")
        dev = round(float(reg.get("max_abs_deviation_mm", 0.0)), 2)
        findings.append(Finding(
            id="",
            type="surface_irregularity",
            confidence=None,
            geometric_deviation_mm=dev,
            description=(
                f"Measured {'depression (farther than' if sign == 'depression' else 'bulge (closer than'} "
                f"the fitted reference plane) of up to {dev} mm. Geometry only; no visual classification."
            ),
            bounding_box_2d={k: float(bbox[k]) for k in ("x", "y", "width", "height")},
            region_center_3d=[round(float(v), 2) for v in c3d] if c3d else None,
        ))
    findings = sort_findings(findings)
    if job_dir is not None and rectified_left_bgr is not None:
        save_finding_crops(findings, rectified_left_bgr, job_dir, inspection_id)
    return DamageDetectionResult(
        findings=findings,
        classifier_status="skipped",
        classifier_error=None,
        stats={"findings_count": len(findings), "surface_irregularities": len(findings)},
    )
