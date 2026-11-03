"""Configuration for the rope, sensors, arms and controller.

Every physical number here is a *simulation guess*. None of them has been
measured on the real rope, camera, load cell or arms; treat them as
uncalibrated until they are. Units: SI (meters, kilograms, newtons, seconds).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RopeConfig:
    """Soft braided cotton rope. Length is easy to change to fit arm reach."""

    length: float = 0.8
    diameter: float = 0.010
    n_segments: int = 48
    mass_per_meter: float = 0.060  # ~60 g/m for 10 mm braided cotton (guess)
    bend_stiffness: float = 3e4  # MuJoCo cable plugin "bend" (Pa-like units), soft
    twist_stiffness: float = 1e5  # MuJoCo cable plugin "twist"
    joint_damping: float = 5e-4
    friction_table: float = 0.5  # rope on table (sliding)
    friction_rope: float = 0.6  # rope on rope (sliding); key for knot behaviour
    axial_stiffness: float = 2000.0  # N (EA): ~1% stretch at 20 N, typical of soft cotton (guess)
    color_rgba: tuple = (0.10, 0.25, 0.85, 1.0)  # blue rope ...

    @property
    def radius(self) -> float:
        return self.diameter / 2

    @property
    def mass(self) -> float:
        return self.mass_per_meter * self.length

    @property
    def segment_length(self) -> float:
        return self.length / self.n_segments


@dataclass
class TableConfig:
    color_rgba: tuple = (0.92, 0.90, 0.85, 1.0)  # ... on a light beige table
    half_size: tuple = (0.6, 0.45)


@dataclass
class CameraConfig:
    """Overhead RGB-D camera looking straight down at the table center."""

    height: float = 0.9  # optical center above table (m)
    width_px: int = 640
    height_px: int = 480
    fovy_deg: float = 45.0
    depth_noise_std: float = 0.001  # m, per-pixel Gaussian
    depth_quantization: float = 0.001  # m
    rgb_noise_std: float = 3.0  # in 0..255 units
    lighting_jitter: float = 0.15  # relative light intensity variation per frame


@dataclass
class ForceSensorConfig:
    """Wrist load cell model (3-axis force at each gripper)."""

    noise_std: float = 0.15  # N
    bias_std: float = 0.10  # N, constant per episode per arm
    time_constant: float = 0.03  # s, first-order low-pass (sensor + filtering lag)
    quantization: float = 0.02  # N


@dataclass
class WorkspaceConfig:
    """Two inexpensive arms on either side of the table. No robot model assumed."""

    arm_bases: tuple = ((-0.45, 0.0), (0.45, 0.0))  # xy of each arm base on table
    reach: float = 0.60  # max horizontal distance from base to gripper (m)
    max_lift: float = 0.05  # max gripper height above table while holding rope (m)
    position_noise: float = 0.003  # m, std of gripper placement error
    grasp_capture_radius: float = 0.012  # m, rope must be this close to grasp
    grip_slip_force: float = 25.0  # N, rope slips out of the gripper above this
    grip_stiffness: float = 2000.0  # N/m, rope squashing in the jaws + arm flex (guess: 2 N per mm)
    grasp_miss_prob: float = 0.03  # chance a grasp closes on nothing
    table_bounds: tuple = ((-0.40, 0.40), (-0.30, 0.30))  # xy region the rope may occupy


@dataclass
class ControlConfig:
    """Pull controller and episode settings."""

    use_force_feedback: bool = True
    force_limit: float = 5.0  # N, stop the pull above this filtered tension
    control_period: float = 0.02  # s (50 Hz)
    pull_speed: float = 0.05  # m/s
    lift_height: float = 0.03  # m, default lift of the pulled point
    max_moves: int = 12
    settle_time: float = 0.5  # s, wait after release before observing


@dataclass
class SimConfig:
    # "pbd": position-based rope (knotbot/sim/pbd.py) that holds tight knots without
    # strands passing through each other. "mujoco": the earlier capsule-chain cable,
    # kept for comparison; it cannot hold a tight knot (docs/design.md section 3).
    engine: str = "pbd"
    timestep: float = 0.002  # MuJoCo engine only
    solver: str = "CG"  # MuJoCo engine only
    settle_time: float = 1.5  # s, settle the generated knot before the episode
    pbd_timestep: float = 0.0005  # s per substep
    pbd_iterations: int = 10
    pbd_spacing: float = 0.01  # m between rope particles (about one diameter)
    pbd_bend: float = 0.001  # very weak bending (soft cotton). Higher values (0.005+) make released tight
    # knots spring open and can even untie themselves, which a real cotton knot does not do.
    pbd_damping: float = 2.0  # 1/s velocity damping (air drag-like; negligible force at 5 cm/s)


@dataclass
class Config:
    rope: RopeConfig = field(default_factory=RopeConfig)
    table: TableConfig = field(default_factory=TableConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    force: ForceSensorConfig = field(default_factory=ForceSensorConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    sim: SimConfig = field(default_factory=SimConfig)


def arm_can_reach(ws: WorkspaceConfig, arm: int, xy: np.ndarray) -> bool:
    base = np.asarray(ws.arm_bases[arm], dtype=float)
    return float(np.linalg.norm(np.asarray(xy, dtype=float)[:2] - base)) <= ws.reach
