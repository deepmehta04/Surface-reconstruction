"""
Per-job pipeline options.

WHY: the original pipeline was hard-wired for crack inspection. Everything a user
may want to change (which stereo matcher, which analysis, how the mesh is built)
now lives in ONE small validated object that is stored next to the job as
``options.json``. Workers on other machines download that file, so local and
distributed execution behave identically.

Backward compatibility: a job with no ``options.json`` gets ``legacy_defaults()``,
which reproduces the old behaviour (SGBM + deviation analysis + crack detection).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

from .. import settings

MATCHERS = ("sgbm", "raft")
# reconstruction: 3D model only | surface: + planar deviation | crack: + deviation + crack classifier
PROFILES = ("reconstruction", "surface", "crack")
MESH_METHODS = ("poisson", "grid")


class OptionsError(ValueError):
    """Raised when a submitted option is invalid."""


@dataclass
class MeshOptions:
    method: str = "poisson"          # "poisson" (smooth, watertight) | "grid" (depth-map triangulation, keeps sharp edges)
    depth: int = field(default_factory=lambda: min(11, max(6, settings.get_mesh_depth())))  # Poisson octree depth (6-11); env SURFACE_MESH_DEPTH sets the default
    density_trim_percent: float = 5.0  # drop the lowest-density x% of Poisson vertices (0-25)
    k_neighbors: int = 30            # neighbours used to estimate normals (10-60)
    max_points: int = 300_000        # cap on points given to Poisson (memory safety)
    max_depth_jump: float = 0.03     # grid mesh: break triangles whose relative depth jump exceeds this

    def validate(self) -> "MeshOptions":
        if self.method not in MESH_METHODS:
            raise OptionsError(f"mesh.method must be one of {MESH_METHODS}, got '{self.method}'.")
        if not 6 <= int(self.depth) <= 11:
            raise OptionsError("mesh.depth must be between 6 and 11.")
        if not 0.0 <= float(self.density_trim_percent) <= 25.0:
            raise OptionsError("mesh.density_trim_percent must be between 0 and 25.")
        if not 10 <= int(self.k_neighbors) <= 60:
            raise OptionsError("mesh.k_neighbors must be between 10 and 60.")
        if not 10_000 <= int(self.max_points) <= 5_000_000:
            raise OptionsError("mesh.max_points must be between 10,000 and 5,000,000.")
        if not 0.002 <= float(self.max_depth_jump) <= 0.5:
            raise OptionsError("mesh.max_depth_jump must be between 0.002 and 0.5.")
        self.depth = int(self.depth)
        self.k_neighbors = int(self.k_neighbors)
        self.max_points = int(self.max_points)
        self.density_trim_percent = float(self.density_trim_percent)
        self.max_depth_jump = float(self.max_depth_jump)
        return self


@dataclass
class PipelineOptions:
    matcher: str = "sgbm"
    profile: str = "reconstruction"
    # Longest image side used for matching. Bigger = more detail but much more RAM/time.
    max_image_side: Optional[int] = 1280
    # Disparity search range; None = choose automatically from calibration / image width.
    max_disparity: Optional[int] = None
    raft_iterations: int = 32
    mesh: MeshOptions = field(default_factory=MeshOptions)

    @property
    def run_deviations(self) -> bool:
        return self.profile in ("surface", "crack")

    @property
    def run_damage(self) -> bool:
        return self.profile == "crack"

    def validate(self) -> "PipelineOptions":
        if self.matcher not in MATCHERS:
            raise OptionsError(f"matcher must be one of {MATCHERS}, got '{self.matcher}'.")
        if self.profile not in PROFILES:
            raise OptionsError(f"analysis profile must be one of {PROFILES}, got '{self.profile}'.")
        if self.max_image_side is not None and not 320 <= int(self.max_image_side) <= 6000:
            raise OptionsError("max_image_side must be between 320 and 6000 pixels.")
        if self.max_disparity is not None and not 16 <= int(self.max_disparity) <= 1024:
            raise OptionsError("max_disparity must be between 16 and 1024 pixels.")
        if not 4 <= int(self.raft_iterations) <= 64:
            raise OptionsError("raft_iterations must be between 4 and 64.")
        self.mesh.validate()
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "PipelineOptions":
        data = dict(data or {})
        mesh_raw = data.pop("mesh", None) or {}
        known_mesh = {k: v for k, v in mesh_raw.items() if k in MeshOptions.__dataclass_fields__}
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k != "mesh"}
        try:
            return cls(mesh=MeshOptions(**known_mesh), **known).validate()
        except (TypeError, ValueError) as exc:
            if isinstance(exc, OptionsError):
                raise
            raise OptionsError(f"Invalid pipeline options: {exc}") from exc

    @classmethod
    def from_json(cls, raw: Optional[str | bytes]) -> "PipelineOptions":
        if not raw:
            return cls.legacy_defaults()
        try:
            return cls.from_dict(json.loads(raw))
        except json.JSONDecodeError as exc:
            raise OptionsError(f"options.json is not valid JSON: {exc.msg}") from exc

    @classmethod
    def legacy_defaults(cls) -> "PipelineOptions":
        """Behaviour before options existed: SGBM, deviations and crack detection."""
        return cls(profile="crack")
