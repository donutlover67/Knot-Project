"""`ArmPair` for the real machine, built from device drivers plus calibration.

This is the hardware twin of `sim_arms.SimArmPair`. The untying method talks to
both through the same `ArmPair` interface, so nothing above this layer changes
between simulation and hardware.

Safety (always on, independent of the untying method's force limit):

* every commanded tool position is clipped to a safe box in the table frame
  (`SafetyConfig.box_min/box_max`), and to the arm's reach disk;
* per-step motion is capped by `max_speed`;
* if any load cell reads more than `hard_force_limit`, or any driver reports a
  fault, all arms stop, both grippers open, and `SafetyStop` is raised. The
  rig then stays latched (`healthy()` is False) until `reset_safety()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from knotbot.config import Config, WorkspaceConfig
from knotbot.core.types import ForceSample, SensorFrame
from knotbot.hardware.base import ArmPair, GraspOutcome
from knotbot.hardware.calibration import RigCalibration
from knotbot.hardware.drivers import ArmDriver, Clock, GripperDriver, LoadCellDriver, RGBDCameraDriver, SystemClock


class SafetyStop(RuntimeError):
    """Raised when a hard safety limit trips. Arms are stopped and grippers opened."""


@dataclass
class SafetyConfig:
    hard_force_limit: float = 25.0  # N, any load cell above this -> emergency stop
    max_speed: float = 0.10  # m/s, cap on any commanded tool speed
    box_min: tuple = (-0.42, -0.32, 0.0)  # table frame, tool point may not leave this box
    box_max: tuple = (0.42, 0.32, 0.15)
    z_floor: float = 0.002  # m, tool point never commanded below this (table at z = 0)


@dataclass
class GraspConfig:
    approach_height: float = 0.06  # m above the table, before descending onto the rope
    grasp_height: Optional[float] = None  # m, tool point height when closing; default = rope radius
    travel_speed: float = 0.08  # m/s for moves without rope in hand
    descend_speed: float = 0.03  # m/s
    park: Sequence = ((-0.40, -0.28, 0.12), (0.40, -0.28, 0.12))  # table frame, out of the camera's way
    position_tolerance: float = 0.002  # m


@dataclass
class _ForceState:
    filtered: np.ndarray = field(default_factory=lambda: np.zeros(3))
    initialized: bool = False


class RealArmPair(ArmPair):
    def __init__(self, config: Config, calibration: RigCalibration, arms: Sequence[ArmDriver],
                 grippers: Sequence[GripperDriver], load_cells: Sequence[LoadCellDriver],
                 camera: RGBDCameraDriver, safety: Optional[SafetyConfig] = None,
                 grasp: Optional[GraspConfig] = None, clock: Optional[Clock] = None,
                 force_time_constant: Optional[float] = None):
        if not (len(arms) == len(grippers) == len(load_cells) == 2 == len(calibration.arms)
                == len(calibration.load_cells)):
            raise ValueError("need exactly two arms, grippers, load cells and their calibrations")
        self.cfg = config
        self.workspace: WorkspaceConfig = config.workspace
        self.control_period = config.control.control_period
        self.calib = calibration
        self.cam_model = calibration.camera.model()
        self.arms, self.grippers, self.load_cells, self.camera = list(arms), list(grippers), list(load_cells), camera
        self.safety = safety or SafetyConfig()
        self.gcfg = grasp or GraspConfig()
        self.clock = clock or SystemClock()
        self.tau = config.force.time_constant if force_time_constant is None else force_time_constant
        self._force = [_ForceState(), _ForceState()]
        self._holding = [False, False]
        self._latched: Optional[str] = None
        self._t_next = self.clock.now()

    # ------------------------------------------------------------ frames ----
    def gripper_position(self, arm: int) -> np.ndarray:
        return self.calib.arms[arm].to_table(self.arms[arm].position())

    def _command(self, arm: int, target_table: np.ndarray) -> None:
        self.arms[arm].command_position(self.calib.arms[arm].from_table(target_table))

    def _safe_target(self, arm: int, target: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(target, float), self.safety.box_min, self.safety.box_max)
        t[2] = max(t[2], self.safety.z_floor)
        base = np.asarray(self.workspace.arm_bases[arm], float)
        d = t[:2] - base
        n = float(np.linalg.norm(d))
        if n > self.workspace.reach:
            t[:2] = base + d * (self.workspace.reach / n)
        return t

    # ------------------------------------------------------------ timing ----
    def _tick(self) -> None:
        """Wait out the rest of this control period, then sample sensors and check safety."""
        self._t_next += self.control_period
        self.clock.sleep(self._t_next - self.clock.now())
        if self.clock.now() > self._t_next + self.control_period:  # fell far behind: resync
            self._t_next = self.clock.now()
        self._sample_forces()
        self._check_safety()

    def _sample_forces(self) -> None:
        alpha = 1.0 if self.tau <= 0 else 1.0 - np.exp(-self.control_period / self.tau)
        for i in (0, 1):
            f = self.calib.load_cells[i].to_newtons(self.load_cells[i].read_raw())
            st = self._force[i]
            st.filtered = f.copy() if not st.initialized else st.filtered + alpha * (f - st.filtered)
            st.initialized = True

    def _check_safety(self) -> None:
        if self._latched:
            raise SafetyStop(self._latched)
        for i in (0, 1):
            if not self.arms[i].ok():
                self._trip(f"arm {i} reported a fault")
            mag = float(np.linalg.norm(self._force[i].filtered))
            if mag > self.safety.hard_force_limit:
                self._trip(f"load cell {i} at {mag:.1f} N > hard limit {self.safety.hard_force_limit:.1f} N")

    def _trip(self, reason: str) -> None:
        self._latched = reason
        for a in self.arms:
            a.stop()
        for g in self.grippers:
            g.open()
        self._holding = [False, False]
        raise SafetyStop(reason)

    def reset_safety(self) -> None:
        """Clear a latched safety stop (after the operator has checked the rig)."""
        self._latched = None
        self._t_next = self.clock.now()

    def healthy(self) -> bool:
        return self._latched is None and all(a.ok() for a in self.arms)

    # ------------------------------------------------------------ motion ----
    def step_toward(self, arm: int, target_xyz: np.ndarray, max_speed: float) -> None:
        speed = min(float(max_speed), self.safety.max_speed)
        cur = self.gripper_position(arm)
        goal = self._safe_target(arm, target_xyz)
        d = goal - cur
        n = float(np.linalg.norm(d))
        step = speed * self.control_period
        nxt = goal if n <= step else cur + d * (step / n)
        self._command(arm, nxt)
        self._tick()

    def hold(self) -> None:
        self._tick()

    def _move_to(self, arm: int, target: np.ndarray, speed: float, max_time: float = 20.0) -> None:
        goal = self._safe_target(arm, target)
        for _ in range(int(max_time / self.control_period)):
            if np.linalg.norm(self.gripper_position(arm) - goal) <= self.gcfg.position_tolerance:
                return
            self.step_toward(arm, goal, speed)
        raise SafetyStop(f"arm {arm} did not reach {np.round(goal, 3)} within {max_time:.0f} s")

    def park(self, arm: int) -> None:
        self._move_to(arm, np.asarray(self.gcfg.park[arm], float), self.gcfg.travel_speed)

    # ----------------------------------------------------------- sensing ----
    def capture(self) -> SensorFrame:
        rgb, depth = self.camera.capture()
        depth = np.asarray(depth, np.float32)
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float32)
        return SensorFrame(rgb=np.asarray(rgb, np.uint8), depth=depth, camera=self.cam_model, time=self.clock.now())

    def read_force(self, arm: int) -> ForceSample:
        if not self._force[arm].initialized:
            self._sample_forces()
        return ForceSample(vector=self._force[arm].filtered.copy(), time=self.clock.now())

    def is_holding(self, arm: int) -> bool:
        return self._holding[arm] and self.grippers[arm].holding()

    # ----------------------------------------------------------- gripper ----
    def _grasp_height(self) -> float:
        return self.gcfg.grasp_height if self.gcfg.grasp_height is not None else self.cfg.rope.radius

    def grasp(self, arm: int, xy: np.ndarray) -> GraspOutcome:
        xy = np.asarray(xy, float)[:2]
        if not self.can_reach(arm, xy):
            return GraspOutcome(False, "unreachable")
        lo, hi = np.asarray(self.safety.box_min[:2]), np.asarray(self.safety.box_max[:2])
        if np.any(xy < lo) or np.any(xy > hi):
            return GraspOutcome(False, "outside safety box")
        self.grippers[arm].open()
        self._move_to(arm, np.r_[xy, self.gcfg.approach_height], self.gcfg.travel_speed)
        self._move_to(arm, np.r_[xy, self._grasp_height()], self.gcfg.descend_speed)
        self.grippers[arm].close()
        self.hold()
        if not self.grippers[arm].holding():
            self.grippers[arm].open()
            self._move_to(arm, np.r_[xy, self.gcfg.approach_height], self.gcfg.descend_speed)
            return GraspOutcome(False, "missed")
        self._holding[arm] = True
        return GraspOutcome(True)

    def release(self, arm: int) -> None:
        """Lower the held point to the table, open, lift clear, and park."""
        if self._latched:
            return
        if self._holding[arm]:
            p = self.gripper_position(arm)
            self._move_to(arm, np.r_[p[:2], self._grasp_height()], self.gcfg.descend_speed)
        self.grippers[arm].open()
        self._holding[arm] = False
        p = self.gripper_position(arm)
        self._move_to(arm, np.r_[p[:2], self.gcfg.approach_height], self.gcfg.descend_speed)
        self.park(arm)
