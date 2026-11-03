"""Physical "is it untied?" test: grab both rope ends and pull them apart.

An untied rope can be pulled nearly straight: the ends separate to almost the
rope's full length while the tension stays low (only table friction). A knot
stops that: before the ends get that far apart the knot cinches and the
tension rises. So:

    passed  = both grippers reached goals `target_fraction * rope_length` apart
    failed  = tension went over the limit first (force feedback), the rope
              slipped out of a gripper, a grasp failed, or the arms stalled

"Passed" is necessary but not sufficient: a rope sliding through closed jaws
also lets the grippers reach their goals. The caller must confirm with the
camera afterwards (the clump episode requires zero crossing spots).

The ends are pulled toward two goals on the line between the arm bases,
centered between them, where both arms reach best. Each arm takes the end on
its own side when it can reach it, otherwise the other end. The test refuses to run (status "unsafe" or "unreachable",
nothing touched) if the ends are too close together, if an arm's travel path
would pass close to the other arm's end, or if the goals are out of reach.

The test uses the same `ArmPair` calls as every other move, so it runs
unchanged on real hardware. A `SafetyStop` from the hardware propagates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from knotbot.config import ControlConfig
from knotbot.hardware.base import ArmPair


@dataclass
class EndPullResult:
    untied: bool
    status: str  # passed | force_limit | slip | grasp_failed | unreachable | unsafe | error | stalled
    separation: float = 0.0  # final distance between the grippers (m)
    peak_tension: float = 0.0  # N, max over both arms
    tensions: list = field(default_factory=list)  # (time, tension arm0, tension arm1) per step
    ends: Optional[np.ndarray] = None  # (2, 2) xy that were grasped, ordered by arm
    notes: str = ""


def _goals(arms: ArmPair, half: float, z: float) -> tuple[np.ndarray, np.ndarray]:
    b0 = np.asarray(arms.workspace.arm_bases[0], float)
    b1 = np.asarray(arms.workspace.arm_bases[1], float)
    u = (b1 - b0) / np.linalg.norm(b1 - b0)
    c = 0.5 * (b0 + b1)
    return np.r_[c - u * half, z], np.r_[c + u * half, z]


def _seg_point_distance(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    ab = b - a
    t = 0.0 if float(ab @ ab) < 1e-12 else float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p))


def _seg_seg_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, n: int = 50) -> float:
    """Approximate minimum distance between two 2D segments (dense sampling)."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    pa = a0 + t * (a1 - a0)
    return min(_seg_point_distance(b0, b1, p) for p in pa)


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
                  force_limit: Optional[float] = None, end_yaws: Optional[Sequence[Optional[float]]] = None,
                  min_end_separation: float = 0.10, path_clearance: float = 0.08,
                  confirm_samples: int = 2, tare_samples: int = 3, backoff: float = 0.01,
                  speed: Optional[float] = None, settle_steps: Optional[int] = None,
                  step_callback=None) -> EndPullResult:
    """Grab both ends, pull them apart, report whether the ends came apart without tension.

    `force_limit` defaults to `ctrl.force_limit`; it only applies with
    `ctrl.use_force_feedback`. `speed` defaults to `ctrl.pull_speed`; a slower
    pull overshoots the limit less when a knot cinches. `end_yaws` are jaw
    angles for the two ends (same order as `ends_xy`), or None.
    """
    ends_in = np.asarray(ends_xy, float).reshape(2, 2)
    yaws_in = list(end_yaws) if end_yaws is not None else [None, None]
    limit = ctrl.force_limit if force_limit is None else float(force_limit)
    z = rope_radius + min(lift, arms.workspace.max_lift)
    g0, g1 = _goals(arms, 0.5 * target_fraction * rope_length, z)
    p1_now = np.asarray(arms.gripper_position(1), float)[:2]
    b0 = np.asarray(arms.workspace.arm_bases[0], float)

    # ---- checks before touching anything; try both arm assignments, preferred one first
    if np.linalg.norm(ends_in[1] - ends_in[0]) < min_end_separation:
        return EndPullResult(False, "unsafe", ends=ends_in, notes="rope ends too close together for two grippers")
    order = [0, 1] if np.linalg.norm(ends_in[0] - b0) <= np.linalg.norm(ends_in[1] - b0) else [1, 0]
    first_problem = None
    for perm in (order, order[::-1]):
        ends, yaws = ends_in[perm], [yaws_in[k] for k in perm]
        if not all(arms.can_reach(a, p) for a, p in ((0, ends[0]), (1, ends[1]), (0, g0), (1, g1))):
            first_problem = first_problem or ("unreachable", "an end or a goal is out of reach")
            continue
        if _seg_point_distance(p1_now, ends[1], ends[0]) < path_clearance:
            first_problem = first_problem or ("unsafe", "arm 1 would travel over arm 0's end")
            continue
        if _seg_seg_distance(ends[0], g0[:2], ends[1], g1[:2]) < path_clearance:
            first_problem = first_problem or ("unsafe", "the two pull paths would cross")
            continue
        break
    else:
        return EndPullResult(False, first_problem[0], ends=ends_in, notes=first_problem[1])
    ends_xy = ends
    res = EndPullResult(False, "error", ends=ends_xy)

    tol = max(2e-3, 1.5 * float(getattr(arms, "position_tolerance", 0.0)))
    held: list[int] = []
    interrupted = False
    try:
        for arm in (0, 1):
            out = arms.grasp(arm, ends_xy[arm], yaw=yaws[arm])
            if not out.success:
                res.status, res.notes = "grasp_failed", f"arm {arm}: {out.reason}"
                return res
            held.append(arm)
        acc = [np.zeros(3), np.zeros(3)]
        for _ in range(tare_samples):
            arms.hold()
            for a in (0, 1):
                acc[a] += np.asarray(arms.read_force(a).vector, float)
        tare = [a / tare_samples for a in acc]

        def tension(a: int) -> float:
            return float(np.linalg.norm(np.asarray(arms.read_force(a).vector, float) - tare[a]))

        goals = (g0, g1)
        speed = ctrl.pull_speed if speed is None else float(speed)
        over = 0
        recent: list = []  # gripper positions over the last steps (to detect a settled deadband)
        path = np.linalg.norm(g0[:2] - ends_xy[0]) + np.linalg.norm(g1[:2] - ends_xy[1]) + 2 * lift
        max_steps = int(3 * path / (speed * arms.control_period)) + 200
        for k in range(max_steps):
            arm = k % 2  # alternate: each arm moves every other control period
            arms.step_toward(arm, goals[arm], speed)
            if step_callback is not None:
                step_callback(arms, k)
            if not arms.healthy():
                res.status, res.notes = "error", "hardware/simulation unhealthy"
                return res
            if not (arms.is_holding(0) and arms.is_holding(1)):
                res.status = "slip"
                return res
            t0, t1 = tension(0), tension(1)
            res.tensions.append((k * arms.control_period, t0, t1))
            res.peak_tension = max(res.peak_tension, t0, t1)
            p0, p1 = arms.gripper_position(0), arms.gripper_position(1)
            res.separation = float(np.linalg.norm(p1[:2] - p0[:2]))
            if ctrl.use_force_feedback:
                over = over + 1 if max(t0, t1) > limit else 0
                if over >= confirm_samples:
                    res.status = "force_limit"
                    _back_off(arms, backoff, speed)
                    return res
            recent = (recent + [(p0, p1)])[-20:]
            settled = (len(recent) == 20 and max(np.linalg.norm(recent[0][0] - p0),
                                                 np.linalg.norm(recent[0][1] - p1)) < 3e-4)
            arrive = 3 * tol if settled else tol  # a servo deadband can stop a few mm short
            if np.linalg.norm(p0 - g0) <= arrive and np.linalg.norm(p1 - g1) <= arrive:
                res.untied, res.status = True, "passed"
                return res
        res.status = "stalled"
        return res
    except Exception as exc:
        try:
            exc.end_pull_result = res  # so the caller can still log the test that tripped
        except AttributeError:
            pass
        raise
    except BaseException as exc:  # KeyboardInterrupt: stop now, no cleanup motion
        interrupted = True
        stop = getattr(arms, "emergency_stop", None)
        if stop is not None:
            stop(f"interrupted: {type(exc).__name__}")
        raise
    finally:
        for arm in (held if not interrupted else []):
            arms.release(arm)  # a latched real rig makes this a no-op
        if held and arms.healthy():
            for _ in range(settle_steps if settle_steps is not None else int(ctrl.settle_time / arms.control_period)):
                arms.hold()
