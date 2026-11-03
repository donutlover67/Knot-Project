"""Loosening move for a tight knot: push rope into the knot from both sides.

A person loosens a jammed knot by holding the rope on both sides close to the
knot and pushing it in, which gives the knot slack. Pulling strands outward,
by contrast, mostly snugs a tight knot further. This move does the same with two
grippers:

1. Each arm grasps the rope where it leaves the knot, `grasp_r` from the knot
   center, on opposite sides.
2. Both arms move toward the knot center by `push` (alternating, one control
   period each), so rope is fed into the knot.
3. If the force on either gripper exceeds `force_limit` (the rope is buckling or
   the knot is jammed solid), the push stops early.
4. Both arms release.

Uses only `ArmPair` calls, so it runs unchanged on real hardware. A `SafetyStop`
from the hardware propagates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from knotbot.config import ControlConfig
from knotbot.hardware.base import ArmPair


@dataclass
class FeedResult:
    status: str  # completed | force_limit | grasp_failed | unreachable | unsafe | slip | error
    pushed: float = 0.0  # m, mean distance the two grippers moved toward the knot
    peak_force: float = 0.0  # N
    grasps: Optional[np.ndarray] = None  # (2, 2), ordered by arm
    forces: list = field(default_factory=list)
    notes: str = ""


def feed_move(arms: ArmPair, grasp_xy: np.ndarray, center_xy: np.ndarray, ctrl: ControlConfig, push: float = 0.02,
              force_limit: float = 5.0, speed: float = 0.02, yaws: Optional[Sequence[Optional[float]]] = None,
              confirm_samples: int = 2, settle_steps: Optional[int] = None) -> FeedResult:
    """Hold the rope at both `grasp_xy` points and push both toward `center_xy` by `push` metres."""
    g = np.asarray(grasp_xy, float).reshape(2, 2)
    center = np.asarray(center_xy, float)[:2]
    yaws = list(yaws) if yaws is not None else [None, None]
    b0 = np.asarray(arms.workspace.arm_bases[0], float)
    if np.linalg.norm(g[1] - b0) < np.linalg.norm(g[0] - b0):  # arm 0 takes the point on its side
        g, yaws = g[::-1].copy(), yaws[::-1]
    res = FeedResult("error", grasps=g)
    if not (arms.can_reach(0, g[0]) and arms.can_reach(1, g[1])):
        res.status = "unreachable"
        return res
    safety = getattr(arms, "safety", None)
    if safety is not None and np.linalg.norm(g[1] - g[0]) < getattr(safety, "min_arm_separation", 0.0) + 0.008:
        res.status, res.notes = "unsafe", "grasp points closer than the grippers can safely work"
        return res
    held: list[int] = []
    interrupted = False
    try:
        for arm in (0, 1):
            out = arms.grasp(arm, g[arm], yaw=yaws[arm])
            if not out.success:
                res.status, res.notes = "grasp_failed", f"arm {arm}: {out.reason}"
                return res
            held.append(arm)
        tare = []
        for a in (0, 1):
            acc = np.zeros(3)
            for _ in range(3):
                arms.hold()
                acc += np.asarray(arms.read_force(a).vector, float)
            tare.append(acc / 3)
        start = [np.asarray(arms.gripper_position(a), float) for a in (0, 1)]
        # Never bring the two grippers closer than the rig allows (real grippers have a size).
        safety = getattr(arms, "safety", None)
        min_sep = float(getattr(safety, "min_arm_separation", 0.0)) + 0.005 if safety is not None else 0.0
        gap0 = float(np.linalg.norm(start[1][:2] - start[0][:2]))
        push = max(0.0, min(push, 0.5 * (gap0 - min_sep)))
        if push < 0.003:
            res.status, res.notes = "unsafe", "grippers would come too close to each other"
            return res
        goals = []
        for a in (0, 1):
            d = center - start[a][:2]
            n = float(np.linalg.norm(d))
            u = d / n if n > 1e-9 else np.zeros(2)
            goals.append(np.r_[start[a][:2] + u * min(push, max(0.0, n - 0.01)), start[a][2]])
        over = 0
        n_steps = int(np.ceil(2 * push / (speed * arms.control_period))) + 40
        for k in range(n_steps):
            a = k % 2
            arms.step_toward(a, goals[a], speed)
            if not arms.healthy():
                res.status = "error"
                return res
            if not (arms.is_holding(0) and arms.is_holding(1)):
                res.status = "slip"
                return res
            f = [float(np.linalg.norm(np.asarray(arms.read_force(i).vector, float) - tare[i])) for i in (0, 1)]
            res.forces.append(tuple(f))
            res.peak_force = max(res.peak_force, *f)
            pos = [np.asarray(arms.gripper_position(i), float) for i in (0, 1)]
            res.pushed = float(np.mean([np.linalg.norm(pos[i][:2] - start[i][:2]) for i in (0, 1)]))
            if ctrl.use_force_feedback:
                over = over + 1 if max(f) > force_limit else 0
                if over >= confirm_samples:
                    res.status = "force_limit"
                    return res
            if all(np.linalg.norm(pos[i] - goals[i]) <= max(2e-3, 1.5 * getattr(arms, "position_tolerance", 0.0))
                   for i in (0, 1)):
                res.status = "completed"
                return res
        res.status = "completed"
        return res
    except BaseException as exc:
        if not isinstance(exc, Exception):  # KeyboardInterrupt: stop now, no cleanup motion
            interrupted = True
            stop = getattr(arms, "emergency_stop", None)
            if stop is not None:
                stop(f"interrupted: {type(exc).__name__}")
        raise
    finally:
        for arm in ([] if interrupted else held):
            arms.release(arm)
        if held and not interrupted and arms.healthy():
            for _ in range(settle_steps if settle_steps is not None else int(ctrl.settle_time / arms.control_period)):
                arms.hold()
