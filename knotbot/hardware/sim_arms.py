"""Simulated two-arm hardware (`ArmPair`) on top of the rope simulator (`config.sim.engine`).

The grippers are kinematic (mocap) points: there is no arm model, no joint
limits or arm dynamics beyond the reach disc and max lift from WorkspaceConfig.
A grasp welds the gripper rigidly (position and orientation, soft constraint)
to the rope at the grasped point.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from knotbot.config import Config
from knotbot.core.types import CameraModel, ForceSample, SensorFrame
from knotbot.hardware.base import ArmPair, GraspOutcome
from knotbot.sim.rope_model import ROPE_MARGIN
from knotbot.sim.sensors import CameraNoise, ForceSensor
from knotbot.sim.pbd_simulator import make_sim
from knotbot.sim.simulator import closest_point_on_segments_xy

N_ARMS = 2


class SimArmPair(ArmPair):
    RELEASE_SPEED = 0.05  # m/s, lowering speed before opening the gripper
    RELEASE_SETTLE = 0.1  # s, simulated after opening

    def __init__(self, config: Config, initial_centerline: np.ndarray, seed: int = 0):
        self.cfg = config
        self.workspace = config.workspace
        self.sim = make_sim(config, initial_centerline, seed=seed)
        self.substeps = max(1, int(round(config.control.control_period / self.sim.timestep)))
        self.control_period = self.substeps * self.sim.timestep
        root = np.random.default_rng(seed)
        r_grasp, r_f0, r_f1, r_cam = root.spawn(4)
        self._rng = r_grasp
        self.force_sensors = [ForceSensor(config.force, r) for r in (r_f0, r_f1)]
        self.camera_noise = CameraNoise(config.camera, r_cam)
        self.slipped = [False, False]
        self.slip_force = [np.zeros(3), np.zeros(3)]  # true weld force at the last slip
        for a in range(N_ARMS):
            self.sim.park(a)
        self.sim.settle(config.sim.settle_time)

    # ---------------------------------------------------------- helpers --
    def ground_truth_centerline(self) -> np.ndarray:
        return self.sim.rope_centerline()

    def camera_model(self) -> CameraModel:
        return self.sim.camera_model()

    @property
    def time(self) -> float:
        return self.sim.time

    def _z_limits(self) -> tuple[float, float]:
        """Gripper z range: rope resting on the table (radius + contact margin) to max_lift above it."""
        r = self.cfg.rope.radius + ROPE_MARGIN
        return r, self.workspace.max_lift + r

    def _clip_target(self, arm: int, target: np.ndarray) -> np.ndarray:
        t = np.asarray(target, dtype=float).copy()
        if t.shape[0] == 2:
            t = np.r_[t, self.sim.gripper_mocap_position(arm)[2]]
        base = np.asarray(self.workspace.arm_bases[arm], dtype=float)
        dxy = t[:2] - base
        n = np.linalg.norm(dxy)
        if n > self.workspace.reach:
            t[:2] = base + dxy * (self.workspace.reach / n)
        lo, hi = self._z_limits()
        t[2] = np.clip(t[2], lo, hi)
        return t

    def _physics_period(self, n_steps: int | None = None) -> None:
        """Step physics, update force sensors and check grip slip every substep."""
        dt = self.sim.timestep
        for _ in range(self.substeps if n_steps is None else n_steps):
            self.sim.step(1)
            for a in range(N_ARMS):
                f = self.sim.weld_force(a)
                if self.sim.is_attached(a) and np.linalg.norm(f) > self.workspace.grip_slip_force:
                    self.sim.detach(a)
                    self.slipped[a] = True
                    self.slip_force[a] = f.copy()
                    f = np.zeros(3)
                self.force_sensors[a].update(f, dt)

    def _support_height(self, arm: int) -> float:
        """Height the held rope point would rest at: table, or on top of another strand."""
        k = self.sim.held_segment(arm)
        p = self.sim.held_point(arm)
        r = self.cfg.rope.radius + ROPE_MARGIN
        V = self.sim.rope_centerline()
        _, dist, pts = closest_point_on_segments_xy(V, p[:2])
        idx = np.arange(len(dist))
        mask = (np.abs(idx - k) >= 3) & (dist < self.cfg.rope.diameter)
        if not np.any(mask):
            return r
        return float(max(r, pts[mask, 2].max() + self.cfg.rope.diameter + ROPE_MARGIN))

    # ------------------------------------------------------- interface --
    def capture(self) -> SensorFrame:
        rgb, depth = self.sim.render_rgbd()
        rgb, depth = self.camera_noise.apply(rgb, depth)
        return SensorFrame(rgb=rgb, depth=depth, camera=self.sim.camera_model(), time=self.sim.time,
                           ground_truth_centerline=self.sim.rope_centerline())

    def grasp(self, arm: int, xy: np.ndarray, yaw: Optional[float] = None,
              z: Optional[float] = None) -> GraspOutcome:
        """Simulated grasp. `yaw` and `z` are accepted but not modelled: the weld
        always takes the topmost strand within the capture radius."""
        xy = np.asarray(xy, dtype=float)[:2]
        if not self.can_reach(arm, xy):
            return GraspOutcome(False, "unreachable")
        if self.sim.is_attached(arm):
            return GraspOutcome(False, "already holding")
        ws = self.workspace
        actual = xy + (self._rng.normal(0.0, ws.position_noise, size=2) if ws.position_noise > 0 else 0.0)
        V = self.sim.rope_centerline()
        t, dist, pts = closest_point_on_segments_xy(V, actual)
        cand = np.nonzero(dist <= ws.grasp_capture_radius)[0]
        miss = self._rng.random() < ws.grasp_miss_prob  # always drawn: keeps RNG streams aligned
        if len(cand) == 0:
            return GraspOutcome(False, "no rope within capture radius")
        # Split candidates into strands (runs of nearby segment indices); grab the top strand.
        strands, cur = [], [cand[0]]
        for c in cand[1:]:
            if c - cur[-1] <= 2:
                cur.append(c)
            else:
                strands.append(cur)
                cur = [c]
        strands.append(cur)
        best = []
        for s in strands:
            s = np.asarray(s)
            j = s[np.argmin(dist[s])]
            best.append(j)
        best = np.asarray(best)
        k = int(best[np.argmax(pts[best, 2])])
        if miss:
            return GraspOutcome(False, "missed")
        self.sim.attach(arm, k, float(t[k]))
        self.slipped[arm] = False
        self.force_sensors[arm].reset()
        self._physics_period()
        return GraspOutcome(True, "")

    def step_toward(self, arm: int, target_xyz: np.ndarray, max_speed: float) -> None:
        """Targets are clipped to the arm's reach disc and to z in [table, max_lift] (rope-center heights)."""
        self._move(arm, self._clip_target(arm, target_xyz), max_speed)

    def _move(self, arm: int, target: np.ndarray, max_speed: float) -> None:
        """One control period: mocap moves at most max_speed*period toward target, interpolated per substep."""
        cur = self.sim.gripper_mocap_position(arm)
        delta = np.asarray(target, dtype=float) - cur
        dist = float(np.linalg.norm(delta))
        frac = 0.0 if dist == 0 else min(1.0, max(0.0, float(max_speed)) * self.control_period / dist)
        for i in range(self.substeps):
            self.sim.set_gripper_mocap(arm, cur + delta * frac * (i + 1) / self.substeps)
            self._physics_period(1)

    def hold(self) -> None:
        self._physics_period()

    def read_force(self, arm: int) -> ForceSample:
        return self.force_sensors[arm].read(self.sim.time)

    def true_force(self, arm: int) -> np.ndarray:
        """Noise-free weld force (simulation only, for evaluation/tests)."""
        return self.sim.weld_force(arm)

    def is_holding(self, arm: int) -> bool:
        return self.sim.is_attached(arm)

    def release(self, arm: int) -> None:
        if self.sim.is_attached(arm):
            target = self.sim.gripper_mocap_position(arm)
            target[2] = self._support_height(arm)
            max_periods = 200
            for _ in range(max_periods):
                if abs(self.sim.gripper_mocap_position(arm)[2] - target[2]) < 1e-6 or not self.sim.is_attached(arm):
                    break
                self._move(arm, target, self.RELEASE_SPEED)
            self.sim.detach(arm)
        self.sim.park(arm)
        self._physics_period(int(round(self.RELEASE_SETTLE / self.sim.timestep)))

    def gripper_position(self, arm: int) -> np.ndarray:
        return self.sim.gripper_mocap_position(arm)

    def healthy(self) -> bool:
        return self.sim.is_stable()
