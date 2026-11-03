"""Calibration data for the real rig, and the math to measure it.

A rig calibration is stored as one JSON file (see `RigCalibration.save/load`):

* camera:     pinhole intrinsics + camera pose in the table frame
* arms[i]:    pose of arm i's base frame in the table frame
* load_cells: per arm, raw-to-newton scale, zero offset, and sensor-to-table rotation

Procedures (all least-squares, tested in tests/test_hardware_real.py):

* `fit_rigid_transform(src, dst)`: Kabsch fit dst ~ R @ src + t. Used for
  - the camera: table markers seen in the depth image (camera frame) vs their
    known table positions;
  - each arm: the tool point touched onto table markers (arm base frame) vs
    their known table positions.
* `fit_load_cell(...)`: zero offset from readings with nothing attached, scale
  from readings with a known hanging mass.
* `fit_rotation(sensor_dirs, table_dirs)`: sensor-to-table rotation of a load
  cell, from forces applied along known table directions (e.g. hang a mass
  over a pulley along +x, +y, and straight down).

Images must be rectified before calibration and use (pinhole model, no lens
distortion term).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from knotbot.core.types import CameraModel

GRAVITY = 9.81


def fit_rigid_transform(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares rigid transform with dst_i ~ R @ src_i + t (no scaling).

    Returns (R (3,3), t (3,), rms residual in meters). Needs >= 3 points that are
    not all on one line.
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError("need two (N, 3) arrays with N >= 3")
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    _check_spread(src - cs)
    H = (src - cs).T @ (dst - cd)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = cd - R @ cs
    rms = float(np.sqrt(np.mean(np.sum((src @ R.T + t - dst) ** 2, axis=1))))
    return R, t, rms


def _check_spread(centered: np.ndarray, min_ratio: float = 0.2) -> None:
    """Reject point sets that are (nearly) collinear: the rotation about that line is
    then poorly determined, and small errors become large far from the points."""
    sv = np.linalg.svd(centered, compute_uv=False)
    if sv[0] < 1e-9 or sv[1] / sv[0] < min_ratio:
        raise ValueError(f"points are (nearly) collinear or coincident (spread ratio "
                         f"{0.0 if sv[0] < 1e-9 else sv[1] / sv[0]:.3f} < {min_ratio}); spread the markers out")


def fit_rotation(src_dirs: np.ndarray, dst_dirs: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares rotation with dst_i ~ R @ src_i (directions, no translation).

    Vectors are normalized first. Returns (R, rms angle error in radians).
    Needs >= 2 non-parallel directions.
    """
    a = np.asarray(src_dirs, float)
    b = np.asarray(dst_dirs, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 2:
        raise ValueError("need two (N, 3) arrays with N >= 2")
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    if np.linalg.svd(a, compute_uv=False)[1] < 0.1:
        raise ValueError("directions are (nearly) parallel")
    U, _S, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    cosang = np.clip(np.sum((a @ R.T) * b, axis=1), -1.0, 1.0)
    return R, float(np.sqrt(np.mean(np.arccos(cosang) ** 2)))


@dataclass
class Pose:
    """Rigid transform: x_table = R @ x_local + t."""

    R: list = field(default_factory=lambda: np.eye(3).tolist())
    t: list = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def to_table(self, x_local: np.ndarray) -> np.ndarray:
        return np.asarray(self.R) @ np.asarray(x_local, float) + np.asarray(self.t)

    def from_table(self, x_table: np.ndarray) -> np.ndarray:
        return np.asarray(self.R).T @ (np.asarray(x_table, float) - np.asarray(self.t))

    def rotate_to_table(self, v_local: np.ndarray) -> np.ndarray:
        return np.asarray(self.R) @ np.asarray(v_local, float)


@dataclass
class CameraCalibration:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    pose: Pose  # camera frame (OpenCV: z forward, y down) -> table frame

    def model(self) -> CameraModel:
        return CameraModel(fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy, width=self.width, height=self.height,
                           R_wc=np.asarray(self.pose.R, float), t_wc=np.asarray(self.pose.t, float))

    @staticmethod
    def from_model(cam: CameraModel) -> "CameraCalibration":
        return CameraCalibration(cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height,
                                 Pose(np.asarray(cam.R_wc).tolist(), np.asarray(cam.t_wc).tolist()))


@dataclass
class LoadCellCalibration:
    """newtons_table = R_sensor_to_table @ (scale * (raw - zero))."""

    scale: list = field(default_factory=lambda: [1.0, 1.0, 1.0])  # N per raw unit, per axis
    zero: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # raw reading with no load
    R_sensor_to_table: list = field(default_factory=lambda: np.eye(3).tolist())

    def to_newtons(self, raw: np.ndarray) -> np.ndarray:
        f = np.asarray(self.scale) * (np.asarray(raw, float) - np.asarray(self.zero))
        return np.asarray(self.R_sensor_to_table) @ f


def fit_load_cell(raw_unloaded: np.ndarray, raw_loaded: np.ndarray, mass_kg: float, axis: int,
                  previous: LoadCellCalibration | None = None) -> LoadCellCalibration:
    """Zero from unloaded readings (K, 3); scale of `axis` from a hanging mass.

    The hanging mass pulls along that sensor axis with m*g newtons. Repeat per
    axis (re-mounting the mass) to fill all three scales; other fields are kept
    from `previous`.
    """
    unloaded = np.atleast_2d(np.asarray(raw_unloaded, float)).mean(axis=0)
    loaded = np.atleast_2d(np.asarray(raw_loaded, float)).mean(axis=0)
    delta = loaded[axis] - unloaded[axis]
    if abs(delta) < 1e-12:
        raise ValueError("loaded and unloaded readings are equal on that axis")
    cal = previous or LoadCellCalibration()
    scale = list(cal.scale)
    scale[axis] = mass_kg * GRAVITY / abs(delta)
    return LoadCellCalibration(scale=scale, zero=unloaded.tolist(), R_sensor_to_table=cal.R_sensor_to_table)


@dataclass
class RigCalibration:
    camera: CameraCalibration
    arms: list  # [Pose, Pose]: arm base frame -> table frame
    load_cells: list  # [LoadCellCalibration, LoadCellCalibration]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def load(path: str | Path) -> "RigCalibration":
        d = json.loads(Path(path).read_text())
        cam = d["camera"]
        return RigCalibration(
            camera=CameraCalibration(**{**cam, "pose": Pose(**cam["pose"])}),
            arms=[Pose(**a) for a in d["arms"]],
            load_cells=[LoadCellCalibration(**c) for c in d["load_cells"]],
        )


def camera_points_from_pixels(cam: CameraCalibration, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Pixels + depth -> points in the CAMERA frame (for fitting the camera pose)."""
    uv = np.atleast_2d(np.asarray(uv, float))
    z = np.asarray(depth, float).reshape(-1)
    return np.stack([(uv[:, 0] - cam.cx) / cam.fx * z, (uv[:, 1] - cam.cy) / cam.fy * z, z], axis=1)


def calibrate_camera_pose(cam: CameraCalibration, marker_uv: np.ndarray, marker_depth: np.ndarray,
                          marker_table_xyz: np.ndarray) -> tuple[CameraCalibration, float]:
    """Camera pose from >= 4 well-spread table markers seen in the image."""
    if len(np.atleast_2d(marker_table_xyz)) < 4:
        raise ValueError("use at least 4 markers spread over the table")
    pc = camera_points_from_pixels(cam, marker_uv, marker_depth)
    R, t, rms = fit_rigid_transform(pc, marker_table_xyz)
    return CameraCalibration(cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height,
                             Pose(R.tolist(), t.tolist())), rms


def calibrate_arm_base(tool_points_arm: np.ndarray, marker_table_xyz: np.ndarray) -> tuple[Pose, float]:
    """Arm base pose from the tool point touched onto >= 4 well-spread table markers."""
    if len(np.atleast_2d(marker_table_xyz)) < 4:
        raise ValueError("use at least 4 markers spread over the arm's reach")
    R, t, rms = fit_rigid_transform(tool_points_arm, marker_table_xyz)
    return Pose(R.tolist(), t.tolist()), rms
