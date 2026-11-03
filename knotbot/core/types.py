"""Plain data types shared by every module.

Nothing here imports MuJoCo or any hardware library. Planner, controller,
perception and topology code may only depend on this module (plus numpy/scipy).

Frames and units
----------------
World frame: origin at the table center, z up, table surface at z = 0.
x to the right and y away from the viewer as seen in the camera image
(image u grows with x, image v grows with -y). Meters, newtons, seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


# ---------------------------------------------------------------- camera ----
@dataclass
class CameraModel:
    """Pinhole camera, OpenCV convention (camera z forward, x right, y down).

    `R_wc` rotates camera-frame vectors into the world frame; `t_wc` is the
    camera center in world coordinates. Depth images store the z coordinate in
    the camera frame (distance along the optical axis), in meters.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    R_wc: np.ndarray  # (3, 3)
    t_wc: np.ndarray  # (3,)

    def world_to_camera(self, p_world: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(p_world, dtype=float))
        return (p - self.t_wc) @ self.R_wc  # R_wc^T (p - t)

    def project(self, p_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> pixel coords (N,2) as (u, v) floats, and depth (N,)."""
        pc = self.world_to_camera(p_world)
        z = pc[:, 2]
        u = self.fx * pc[:, 0] / z + self.cx
        v = self.fy * pc[:, 1] / z + self.cy
        return np.stack([u, v], axis=1), z

    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Pixels (N,2) with depth (N,) -> world points (N,3)."""
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        depth = np.asarray(depth, dtype=float).reshape(-1)
        x = (uv[:, 0] - self.cx) / self.fx * depth
        y = (uv[:, 1] - self.cy) / self.fy * depth
        pc = np.stack([x, y, depth], axis=1)
        return pc @ self.R_wc.T + self.t_wc

    @staticmethod
    def overhead(height: float, width_px: int, height_px: int, fovy_deg: float) -> "CameraModel":
        """Camera at (0, 0, height) looking straight down; image up = world +y."""
        f = 0.5 * height_px / np.tan(np.deg2rad(fovy_deg) / 2)
        # camera x = world x, camera y = world -y, camera z = world -z
        R_wc = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
        return CameraModel(
            fx=f, fy=f, cx=(width_px - 1) / 2, cy=(height_px - 1) / 2,
            width=width_px, height=height_px,
            R_wc=R_wc, t_wc=np.array([0.0, 0.0, height]),
        )


@dataclass
class SensorFrame:
    """One camera capture."""

    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32, meters along optical axis
    camera: CameraModel
    time: float = 0.0
    # Simulation only: the true rope centerline (N,3), ordered end A -> end B.
    # Real hardware sets this to None. Only OraclePerception may read it.
    ground_truth_centerline: Optional[np.ndarray] = None


@dataclass
class ForceSample:
    """Wrist load cell reading: force the rope exerts on the gripper (world frame)."""

    vector: np.ndarray  # (3,) N
    time: float = 0.0

    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(self.vector))


# ------------------------------------------------------- knot diagrams ----
@dataclass
class Crossing:
    """A crossing in the table-plane (xy) projection of an ordered centerline.

    Positions along the rope are arc lengths in meters measured from the first
    point of the centerline (end A).
    """

    point: np.ndarray  # (2,) xy of the crossing
    over_s: float  # arc length of the strand on top
    under_s: float  # arc length of the strand underneath
    sign: int  # +1 / -1, right-hand rule with the centerline orientation
    height_gap: float = 0.0  # z(over) - z(under) at the crossing, meters


@dataclass
class Diagram:
    """Planar diagram: ordered centerline plus all of its crossings."""

    centerline: np.ndarray  # (N, 3), ordered end A -> end B
    arc_length: np.ndarray  # (N,), cumulative arc length, arc_length[0] = 0
    crossings: list[Crossing] = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(self.arc_length[-1])

    def point_at(self, s: float) -> np.ndarray:
        """Interpolated 3D centerline point at arc length s (clipped to the rope)."""
        s = float(np.clip(s, 0.0, self.length))
        return np.array([np.interp(s, self.arc_length, self.centerline[:, k]) for k in range(3)])

    def tangent_at(self, s: float, ds: float = 0.01) -> np.ndarray:
        """Unit tangent (3,) at arc length s, pointing toward increasing s."""
        a = self.point_at(s - ds)
        b = self.point_at(s + ds)
        t = b - a
        n = np.linalg.norm(t)
        return t / n if n > 0 else np.array([1.0, 0.0, 0.0])

    def passes(self) -> list[tuple[float, int, bool]]:
        """All strand passes ordered along the rope: (s, crossing_index, is_over)."""
        out = []
        for i, c in enumerate(self.crossings):
            out.append((c.over_s, i, True))
            out.append((c.under_s, i, False))
        out.sort(key=lambda x: x[0])
        return out


@dataclass
class Observation:
    """What perception tells the planner. Same type for oracle and camera."""

    diagram: Diagram
    source: str  # "oracle" or "camera"
    valid: bool = True  # False if perception could not trace the rope
    notes: str = ""

    @property
    def centerline(self) -> np.ndarray:
        return self.diagram.centerline


# ---------------------------------------------------------------- moves ----
@dataclass
class GraspSpec:
    """Where and how a gripper should grasp.

    `yaw` is the direction the jaws close along, as an angle in the table plane
    (radians from +x). It should be perpendicular to the rope at the grasp
    point; None lets the hardware use its default. `z` is the height of the
    rope's centerline at the grasp point (a strand lying on another strand is
    higher than one on the table); None means the rope lies on the table.
    """

    xy: np.ndarray  # (2,)
    s: float  # arc length along the observed centerline (planner bookkeeping)
    arm: int  # which arm (0 or 1)
    yaw: Optional[float] = None
    z: Optional[float] = None


@dataclass
class Move:
    """One grasp -> pull -> release action for two grippers.

    1. If `anchor` is set, that arm grasps and holds its point still (pins it).
    2. The `pull` arm grasps its point and lifts it by `lift` meters.
    3. The pull arm moves `distance` meters along `direction` (unit xy vector)
       at `speed`, while staying at the lifted height.
       With force feedback, the pull stops early when tension > force_limit.
    4. Both grippers lower the rope back to the table and release.
    """

    pull: GraspSpec
    direction: np.ndarray  # (2,) unit vector in the table plane
    distance: float
    lift: float = 0.03
    anchor: Optional[GraspSpec] = None
    speed: float = 0.05
    label: str = ""  # planner strategy name, for logs


class MoveStatus(str, Enum):
    COMPLETED = "completed"  # pulled the full distance
    FORCE_LIMIT = "force_limit"  # stopped early by force feedback
    SLIP = "slip"  # rope slipped out of a gripper
    GRASP_FAILED = "grasp_failed"  # gripper closed on nothing
    UNREACHABLE = "unreachable"  # target outside arm reach / workspace
    ERROR = "error"  # simulation unstable or hardware fault


@dataclass
class PullStep:
    """One control-period sample during a pull."""

    time: float
    gripper_pos: np.ndarray  # (3,)
    tension: float  # filtered load-cell magnitude at the pulling gripper, N
    anchor_tension: float = 0.0  # same for the anchor gripper (0 if no anchor)


@dataclass
class MoveResult:
    move: Move
    status: MoveStatus
    distance_pulled: float = 0.0
    peak_tension: float = 0.0
    steps: list[PullStep] = field(default_factory=list)
    notes: str = ""
