"""Physical "is it untied?" test: grab both rope ends and pull them apart.

An untied rope can be pulled nearly straight: the ends separate to almost the
rope's full length while the tension stays low (only table friction). A knot
stops that: before the ends get far apart, the knot cinches and the tension
rises. So:

    passed  = ends reached `target_fraction * rope_length` apart
    failed  = tension went over the limit first (force feedback), or the rope
              slipped out of a gripper (no force feedback), or a grasp failed

The ends are pulled toward two fixed goals on the line between the arm bases,
centered on the table, because that is where both arms reach best. Each arm
takes the end that is closer to its own side.

The test uses the same `ArmPair` calls as every other move, so it runs
unchanged on real hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from knotbot.config import ControlConfig
from knotbot.hardware.base import ArmPair


@dataclass
class EndPullResult:
    untied: bool
    status: str  # "passed" | "force_limit" | "slip" | "grasp_failed" | "unreachable" | "error" | "stalled"
    separation: float = 0.0  # final distance between the grippers (m)
    peak_tension: float = 0.0  # N, max over both arms
    tensions: list = field(default_factory=list)  # (time, tension arm0, tension arm1) per step
    ends: Optional[np.ndarray] = None  # (2, 2) xy that were grasped, ordered by arm


def _goals(arms: ArmPair, half: float, z: float) -> tuple[np.ndarray, np.ndarray]:
    b0 = np.asarray(arms.workspace.arm_bases[0], float)
    b1 = np.asarray(arms.workspace.arm_bases[1], float)
    u = (b1 - b0) / np.linalg.norm(b1 - b0)
    c = 0.5 * (b0 + b1)
    return np.r_[c - u * half, z], np.r_[c + u * half, z]


def _back_off(arms: ArmPair, distance: float, speed: float) -> None:
    """Move both held ends `distance` toward each other to relieve tension before releasing."""
    p0, p1 = arms.gripper_position(0), arms.gripper_position(1)
    u = p1[:2] - p0[:2]
    n = float(np.linalg.norm(u))
    if n < 1e-9 or distance <= 0:
        return
    u /= n
    goals = (np.r_[p0[:2] + u * distance, p0[2]], np.r_[p1[:2] - u * distance, p1[2]])
    steps = int(np.ceil(distance / (speed * arms.control_period))) + 1
    for k in range(2 * steps):
        arms.step_toward(k % 2, goals[k % 2], speed)


def end_pull_test(arms: ArmPair, ends_xy: np.ndarray, ctrl: ControlConfig, rope_length: float,
                  rope_radius: float, target_fraction: float = 0.93, lift: float = 0.03,
                  confirm_samples: int = 2, tare_samples: int = 3, settle_steps: Optional[int] = None,
                  backoff: float = 0.01, step_callback=None) -> EndPullResult:
    """Grab both ends, pull them apart, report whether the rope came straight without a knot."""
    ends_xy = np.asarray(ends_xy, float).reshape(2, 2)
    b0 = np.asarray(arms.workspace.arm_bases[0], float)
    # Arm 0 takes the end closer to its base (the other end goes to arm 1).
    if np.linalg.norm(ends_xy[1] - b0) < np.linalg.norm(ends_xy[0] - b0):
        ends_xy = ends_xy[::-1]
    z = rope_radius + min(lift, arms.workspace.max_lift)
    g0, g1 = _goals(arms, 0.5 * target_fraction * rope_length, z)
    if not all(arms.can_reach(a, p) for a, p in ((0, ends_xy[0]), (1, ends_xy[1]), (0, g0), (1, g1))):
        return EndPullResult(False, "unreachable", ends=ends_xy)

    held: list[int] = []
    res = EndPullResult(False, "error", ends=ends_xy)
    try:
        for arm in (0, 1):
            if not arms.grasp(arm, ends_xy[arm]).success:
                res.status = "grasp_failed"
                return res
            held.append(arm)
        tare = [np.mean([arms.read_force(a).vector for _ in range(tare_samples)], axis=0) for a in (0, 1)]

        def tension(a: int) -> float:
            return float(np.linalg.norm(arms.read_force(a).vector - tare[a]))

        goals = (g0, g1)
        speed = ctrl.pull_speed
        over = 0
        max_steps = int(4 * (np.linalg.norm(g0[:2] - ends_xy[0]) + np.linalg.norm(g1[:2] - ends_xy[1]) + 2 * lift)
                        / (speed * arms.control_period)) + 50
        for k in range(max_steps):
            arm = k % 2  # alternate: each arm moves every other control period
            arms.step_toward(arm, goals[arm], speed)
            if step_callback is not None:
                step_callback(arms, k)
            if not arms.healthy():
                res.status = "error"
                return res
            if not (arms.is_holding(0) and arms.is_holding(1)):
                res.status = "slip"
                return res
            t0, t1 = tension(0), tension(1)
            res.tensions.append((k * arms.control_period, t0, t1))
            res.peak_tension = max(res.peak_tension, t0, t1)
            if ctrl.use_force_feedback:
                over = over + 1 if max(t0, t1) > ctrl.force_limit else 0
                if over >= confirm_samples:
                    res.status = "force_limit"
                    _back_off(arms, backoff, speed)
                    return res
            p0, p1 = arms.gripper_position(0), arms.gripper_position(1)
            res.separation = float(np.linalg.norm(p1[:2] - p0[:2]))
            if np.linalg.norm(p0 - g0) < 2e-3 and np.linalg.norm(p1 - g1) < 2e-3:
                res.untied = True
                res.status = "passed"
                return res
        res.status = "stalled"
        return res
    finally:
        for arm in held:
            arms.release(arm)
        for _ in range(settle_steps if settle_steps is not None else int(ctrl.settle_time / arms.control_period)):
            arms.hold()
