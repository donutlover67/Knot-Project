"""`ArmPair` for the real machine, built from device drivers plus calibration.

This is the hardware twin of `sim_arms.SimArmPair`. The untying method talks to
both through the same `ArmPair` interface, so nothing above this layer changes
between simulation and hardware.

Motion
------
Each arm follows a *setpoint* that moves toward the goal by at most
`speed * control_period` per period, and the setpoint (not the measured
position) is what gets commanded. A servo that lags or has a small deadband
therefore still converges. If the measured position falls more than
`max_tracking_error` behind the setpoint, the arm is blocked by something
(rope jammed, collision, driver fault) and the rig trips.

Safety (always on, independent of the untying method's force limit)
------------------------------------------------------------------
* Every setpoint is clipped to a safe box in the table frame, above `z_floor`,
  and to the arm's reach disk. Arm bases come from the calibration.
* A setpoint closer than `min_arm_separation` to the other arm's tool point is
  refused and trips the rig.
* Any load cell above `hard_force_limit`, any driver fault or exception, a
  tracking error, or a motion timeout calls `emergency_stop`: both arms stop,
  both grippers open, the rig latches (`healthy()` is False) and `SafetyStop`
  is raised. While latched, no method moves anything; motion methods raise
  `SafetyStop` immediately. `reset_safety()` clears the latch after the
  operator has checked the rig.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from knotbot.config import Config
from knotbot.core.types import ForceSample, SensorFrame
from knotbot.hardware.base import ArmPair, GraspOutcome, SafetyStop
from knotbot.hardware.calibration import RigCalibration
from knotbot.hardware.drivers import ArmDriver, Clock, GripperDriver, LoadCellDriver, RGBDCameraDriver, SystemClock

__all__ = ["RealArmPair", "SafetyConfig", "GraspConfig", "SafetyStop"]


@dataclass
class SafetyConfig:
    hard_force_limit: float = 25.0  # N, any load cell above this -> emergency stop
    max_speed: float = 0.10  # m/s, cap on any commanded tool speed
    box_min: tuple = (-0.42, -0.32, 0.0)  # table frame; tool point setpoints stay inside this box
    box_max: tuple = (0.42, 0.32, 0.15)
    z_floor: float = 0.002  # m, tool point never commanded below this (table at z = 0)
    min_arm_separation: float = 0.06  # m, minimum 3D distance between the two tool points
    max_tracking_error: float = 0.02  # m, measured position this far from the setpoint -> blocked
    move_timeout_margin: float = 3.0  # s, allowed beyond the nominal duration of a point-to-point move


@dataclass
class GraspConfig:
    approach_height: float = 0.06  # m above the table: travel height with an empty gripper
    travel_speed: float = 0.08  # m/s for moves without rope in hand
    descend_speed: float = 0.03  # m/s
    park: Sequence = ((-0.40, -0.28, 0.12), (0.40, -0.28, 0.12))  # table frame, out of the camera's way
    position_tolerance: float = 0.002  # m, set to the arms' repeatability
    deadband_tolerance: float = 0.006  # m, a settled arm this close to its goal counts as arrived
    default_jaw_yaw: float = np.pi / 2  # rad, table frame, used when a grasp gives no jaw angle
    lower_force_rise: float = 2.0  # N, release: stop lowering when tension rises this much
    lower_max_drop: float = 0.06  # m, release: never lower further than this before opening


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
        # Reach is measured from the CALIBRATED arm bases, not the nominal config values.
        bases = tuple(tuple(float(v) for v in np.asarray(p.t, float)[:2]) for p in calibration.arms)
        if np.linalg.norm(np.subtract(bases[0], bases[1])) < 0.2:
            raise ValueError(f"calibrated arm bases {bases} are less than 0.2 m apart; check the arm calibration")
        self.workspace = dataclasses.replace(config.workspace, arm_bases=bases)
        self.control_period = config.control.control_period
        self.calib = calibration
        self.cam_model = calibration.camera.model()
        self.arms, self.grippers, self.load_cells, self.camera = list(arms), list(grippers), list(load_cells), camera
        self.safety = safety or SafetyConfig()
        self.gcfg = grasp or GraspConfig()
        self.position_tolerance = self.gcfg.position_tolerance
        self.clock = clock or SystemClock()
        self.tau = config.force.time_constant if force_time_constant is None else force_time_constant
        if not 0 < config.control.force_limit < self.safety.hard_force_limit:
            raise ValueError(f"force limit {config.control.force_limit} N must be > 0 and below the hard "
                             f"limit {self.safety.hard_force_limit} N")
        self._latched: Optional[str] = None
        self._reset_state()

    def _reset_state(self) -> None:
        self._filtered = [np.zeros(3), np.zeros(3)]
        self._filter_ready = [False, False]
        self._setpoint: list[Optional[np.ndarray]] = [None, None]
        self._holding = [False, False]
        self._t_next = self.clock.now()

    # ------------------------------------------------------------ safety ----
    def emergency_stop(self, reason: str) -> None:
        """Stop both arms, open both grippers, latch. Never raises."""
        if self._latched is None:
            self._latched = reason
        for dev in (*self.arms, *self.grippers):
            try:
                (dev.stop if isinstance(dev, ArmDriver) else dev.open)()
            except Exception:  # keep going: the other devices must still be stopped
                pass
        self._holding = [False, False]
        self._setpoint = [None, None]

    def _trip(self, reason: str) -> None:
        self.emergency_stop(reason)
        raise SafetyStop(reason)

    def _guard(self) -> None:
        if self._latched is not None:
            raise SafetyStop(f"rig is stopped: {self._latched}")

    def reset_safety(self) -> None:
        """Clear a latched stop after the operator has checked the rig.

        Grippers stay open, the force filters and setpoints restart from the
        current readings.
        """
        self._latched = None
        self._reset_state()

    def healthy(self) -> bool:
        if self._latched is not None:
            return False
        try:
            return all(a.ok() for a in self.arms)
        except Exception:
            return False

    def can_reach(self, arm: int, xyz: np.ndarray) -> bool:
        p = np.asarray(xyz, float)
        lo, hi = np.asarray(self.safety.box_min, float), np.asarray(self.safety.box_max, float)
        n = len(p)
        if np.any(p[:2] < lo[:2]) or np.any(p[:2] > hi[:2]) or (n >= 3 and not lo[2] <= p[2] <= hi[2]):
            return False
        return super().can_reach(arm, p)

    # ------------------------------------------------------------ frames ----
    def _measured(self, arm: int) -> np.ndarray:
        return self.calib.arms[arm].to_table(self.arms[arm].position())

    def gripper_position(self, arm: int) -> np.ndarray:
        try:
            return self._measured(arm)
        except SafetyStop:
            raise
        except Exception as exc:
            self._trip(f"arm {arm} position read failed: {type(exc).__name__}: {exc}")

    def _clip(self, arm: int, target: np.ndarray) -> np.ndarray:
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
        """Wait out the rest of this control period, sample sensors, check limits."""
        self._t_next += self.control_period
        self.clock.sleep(self._t_next - self.clock.now())
        if self.clock.now() > self._t_next + self.control_period:  # fell far behind: resync
            self._t_next = self.clock.now()
        try:
            self._sample_forces()
            faults = [i for i in (0, 1) if not self.arms[i].ok()]
            measured = [self._measured(i) for i in (0, 1)]
        except Exception as exc:
            self._trip(f"driver error: {type(exc).__name__}: {exc}")
        if faults:
            self._trip(f"arm {faults[0]} reported a fault")
        for i in (0, 1):
            mag = float(np.linalg.norm(self._filtered[i]))
            if mag > self.safety.hard_force_limit:
                self._trip(f"load cell {i} at {mag:.1f} N > hard limit {self.safety.hard_force_limit:.1f} N")
            sp = self._setpoint[i]
            if sp is not None and np.linalg.norm(measured[i] - sp) > self.safety.max_tracking_error:
                self._trip(f"arm {i} is {1000 * np.linalg.norm(measured[i] - sp):.0f} mm from its setpoint "
                           "(blocked or faulty)")

    def _sample_forces(self) -> None:
        alpha = 1.0 if self.tau <= 0 else 1.0 - np.exp(-self.control_period / self.tau)
        for i in (0, 1):
            f = self.calib.load_cells[i].to_newtons(self.load_cells[i].read_raw())
            if not self._filter_ready[i]:
                self._filtered[i] = f.copy()
                self._filter_ready[i] = True
            else:
                self._filtered[i] = self._filtered[i] + alpha * (f - self._filtered[i])

    # ------------------------------------------------------------ motion ----
    def step_toward(self, arm: int, target_xyz: np.ndarray, max_speed: float) -> None:
        self._guard()
        speed = min(float(max_speed), self.safety.max_speed)
        if speed <= 0:
            raise ValueError("speed must be positive")
        sp = self._setpoint[arm] if self._setpoint[arm] is not None else self.gripper_position(arm)
        goal = self._clip(arm, target_xyz)
        d = goal - sp
        n = float(np.linalg.norm(d))
        step = speed * self.control_period
        nxt = goal if n <= step else sp + d * (step / n)
        other = self._setpoint[1 - arm] if self._setpoint[1 - arm] is not None else self.gripper_position(1 - arm)
        if np.linalg.norm(nxt - other) < self.safety.min_arm_separation:
            self._trip(f"arm {arm} would come within {self.safety.min_arm_separation * 1000:.0f} mm of arm {1 - arm}")
        try:
            self.arms[arm].command_position(self.calib.arms[arm].from_table(nxt))
        except Exception as exc:
            self._trip(f"arm {arm} command failed: {type(exc).__name__}: {exc}")
        self._setpoint[arm] = nxt
        self._tick()

    def hold(self) -> None:
        self._guard()
        self._tick()

    def _move_to(self, arm: int, target: np.ndarray, speed: float) -> None:
        """Point-to-point move; trips the rig if it does not arrive in time."""
        self._guard()
        goal = self._clip(arm, target)
        start = self._setpoint[arm] if self._setpoint[arm] is not None else self.gripper_position(arm)
        speed = min(speed, self.safety.max_speed)
        budget = float(np.linalg.norm(goal - start)) / speed + self.safety.move_timeout_margin
        settle_window = max(5, int(round(0.2 / self.control_period)))
        history: list[np.ndarray] = []
        for _ in range(int(np.ceil(budget / self.control_period)) + 1):
            pos = self.gripper_position(arm)
            at_goal = self._setpoint[arm] is not None and np.allclose(self._setpoint[arm], goal)
            err = float(np.linalg.norm(pos - goal))
            if at_goal and err <= self.position_tolerance:
                return
            history = (history + [pos])[-settle_window:]
            if (at_goal and len(history) == settle_window and err <= self.gcfg.deadband_tolerance
                    and float(np.linalg.norm(history[0] - pos)) < 1e-4):
                return  # servo deadband: stopped a little short and no longer moving
            self.step_toward(arm, goal, speed)
        self._trip(f"arm {arm} did not reach {np.round(goal, 3).tolist()} within {budget:.1f} s")

    def _travel(self, arm: int, xy: np.ndarray, z: float, speed: float) -> None:
        """Up to travel height, across, then down: never sweep low across the table."""
        p = self.gripper_position(arm)
        travel_z = max(self.gcfg.approach_height, float(p[2]))
        if np.linalg.norm(p[:2] - xy) > self.position_tolerance:
            self._move_to(arm, np.r_[p[:2], travel_z], self.gcfg.descend_speed)
            self._move_to(arm, np.r_[xy, travel_z], speed)
        self._move_to(arm, np.r_[xy, z], self.gcfg.descend_speed)

    def park(self, arm: int) -> None:
        park = np.asarray(self.gcfg.park[arm], float)
        self._travel(arm, park[:2], float(park[2]), self.gcfg.travel_speed)

    # ----------------------------------------------------------- sensing ----
    def capture(self) -> SensorFrame:
        self._guard()
        try:
            rgb, depth = self.camera.capture()
        except Exception as exc:
            self._trip(f"camera error: {type(exc).__name__}: {exc}")
        depth = np.asarray(depth, np.float32)
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float32)
        return SensorFrame(rgb=np.asarray(rgb, np.uint8), depth=depth, camera=self.cam_model, time=self.clock.now())

    def read_force(self, arm: int) -> ForceSample:
        self._guard()
        if not self._filter_ready[arm]:
            try:
                self._sample_forces()
            except Exception as exc:
                self._trip(f"load cell error: {type(exc).__name__}: {exc}")
        return ForceSample(vector=self._filtered[arm].copy(), time=self.clock.now())

    def is_holding(self, arm: int) -> bool:
        if not self._holding[arm]:
            return False
        try:
            return bool(self.grippers[arm].holding())
        except Exception as exc:
            self._trip(f"gripper {arm} error: {type(exc).__name__}: {exc}")

    # ----------------------------------------------------------- gripper ----
    def _grip(self, arm: int, action: str) -> None:
        try:
            getattr(self.grippers[arm], action)()
        except Exception as exc:
            self._trip(f"gripper {arm} {action} failed: {type(exc).__name__}: {exc}")

    def grasp(self, arm: int, xy: np.ndarray, yaw: Optional[float] = None,
              z: Optional[float] = None) -> GraspOutcome:
        self._guard()
        xy = np.asarray(xy, float)[:2]
        z_grasp = self.cfg.rope.radius if z is None else float(z)
        if not self.can_reach(arm, np.r_[xy, z_grasp]):
            return GraspOutcome(False, "unreachable")
        other = self.gripper_position(1 - arm)
        if np.linalg.norm(other[:2] - xy) < self.safety.min_arm_separation:
            return GraspOutcome(False, "too close to the other arm")
        if self._holding[arm]:
            return GraspOutcome(False, "already holding")
        self._grip(arm, "open")
        p = self.gripper_position(arm)
        self._move_to(arm, np.r_[p[:2], max(self.gcfg.approach_height, float(p[2]))], self.gcfg.descend_speed)
        if yaw is None:
            yaw = self.gcfg.default_jaw_yaw  # always command a defined wrist angle
        base_yaw = float(np.arctan2(self.calib.arms[arm].R[1][0], self.calib.arms[arm].R[0][0]))
        try:
            self.arms[arm].set_jaw_angle(float(yaw) - base_yaw)
        except Exception as exc:
            self._trip(f"arm {arm} wrist rotation failed: {type(exc).__name__}: {exc}")
        self._travel(arm, xy, z_grasp, self.gcfg.travel_speed)
        self._grip(arm, "close")
        self.hold()
        if not self.grippers[arm].holding():
            self._grip(arm, "open")
            self._move_to(arm, np.r_[xy, self.gcfg.approach_height], self.gcfg.descend_speed)
            return GraspOutcome(False, "missed")
        self._holding[arm] = True
        return GraspOutcome(True)

    def release(self, arm: int) -> None:
        """Lower the held point only until it rests on something, open, lift clear, park.

        Does nothing while latched (the emergency stop already opened the grippers).
        """
        if self._latched is not None:
            return
        if self._holding[arm]:
            self._lower_until_supported(arm)
        self._grip(arm, "open")
        self._holding[arm] = False
        p = self.gripper_position(arm)
        self._move_to(arm, np.r_[p[:2], max(self.gcfg.approach_height, float(p[2]))], self.gcfg.descend_speed)
        self.park(arm)

    def _lower_until_supported(self, arm: int) -> None:
        """Descend toward the table; stop when the tension rises (rope pressed on something),
        when the arm stops making progress, or after `lower_max_drop`."""
        p0 = self.gripper_position(arm)
        floor = max(self.cfg.rope.radius, float(p0[2]) - self.gcfg.lower_max_drop)
        target = np.r_[p0[:2], floor]
        t_min = float(np.linalg.norm(self.read_force(arm).vector))
        step = self.gcfg.descend_speed * self.control_period
        n_max = int(np.ceil((p0[2] - floor) / step)) + int(self.safety.move_timeout_margin / self.control_period)
        for _ in range(max(n_max, 1)):
            if self.gripper_position(arm)[2] <= floor + self.position_tolerance:
                return
            self.step_toward(arm, target, self.gcfg.descend_speed)
            t = float(np.linalg.norm(self.read_force(arm).vector))
            t_min = min(t_min, t)
            if t - t_min > self.gcfg.lower_force_rise:
                self._setpoint[arm] = self.gripper_position(arm)  # stop here, do not press further
                return
