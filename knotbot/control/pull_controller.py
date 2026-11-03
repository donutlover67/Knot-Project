"""Force-guarded execution of one grasp -> lift -> pull -> release move.

`execute_move(arms, move, ctrl)` is the only function the episode loop needs.
It talks to the robot exclusively through `knotbot.hardware.base.ArmPair`, so
the same code drives the simulator and (later) real arms.

Sequence
--------
1. Reach check (no rope contact): both grasp points, and the lifted pull end
   point. If the end point is out of reach the pull distance is truncated to
   the reachable part when at least `min_pull` (3 cm) remains (noted in
   `MoveResult.notes`), otherwise the move returns UNREACHABLE untouched.
2. Grasp: anchor arm first (it pins the knot before anything moves), then the
   pull arm. A failed grasp gives GRASP_FAILED.
3. Tare: with both grippers closed and the rope at rest, average a few
   load-cell readings per arm and subtract that vector afterwards (removes
   load-cell bias and gripper weight; real load cells drift between moves).
4. Lift the pulled point by `move.lift` (clipped to workspace.max_lift).
5. Pull along `move.direction` at `move.speed`, one control period per step.
   Every step (lift and pull) logs a PullStep, calls `step_callback(arms, i)`,
   and checks, in this order: `arms.healthy()` (ERROR), `is_holding` on every
   gripper in use (SLIP), and, with force feedback only, tension.
6. Lower the pulled point back to table height and release; the pull arm is
   released first, then the anchor. Then `hold()` for `ctrl.settle_time`.
   The descent is force guarded in BOTH modes: it stops as soon as the tension
   rises by more than `lower_force_limit` (2 N) above its lowest value during
   the descent, which happens when the held point is
   being pressed down onto another strand (seen in simulation: 8-14 N spikes
   right at the end of otherwise low-tension moves). This guard belongs to
   placing the rope, not to the pull, so the no-force-feedback comparison
   (open-loop pulls) is unaffected.

Force rule (force feedback on)
------------------------------
Tension is the tared, filtered load-cell magnitude. The guard uses the larger
of the pull-arm and anchor-arm tension (a cinching knot loads the anchor as
much as the puller). The pull stops with FORCE_LIMIT once the tension exceeds
`ctrl.force_limit` on `force_confirm_samples` (default 2) consecutive control
periods. One extra 20 ms period rejects single-sample noise spikes and costs
about 1 mm of extra travel at 5 cm/s. On FORCE_LIMIT the gripper backs off
`backoff` (1 cm) along -direction while lowering, to relieve the tension
before the rope is released, so the knot does not snap tighter.

Without force feedback the pull never stops for force (open loop, full
distance); slip, health and errors still end the move.

`peak_tension` is the maximum tared tension over both grippers for the whole
move (lift, pull and the lowering/back-off). `distance_pulled` is the pull
gripper's displacement along `direction` from where the pull started, at the
moment the pull ended (before any back-off). `steps` holds the lift and pull
samples (PullStep.time = seconds since the lift started); lowering samples are
not logged.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from knotbot.config import ControlConfig
from knotbot.core.types import Move, MoveResult, MoveStatus, PullStep
from knotbot.hardware.base import ArmPair, SafetyStop

StepCallback = Callable[[ArmPair, int], None]


class _Stop(Exception):
    """Internal: ends the lift/pull phase with a status."""

    def __init__(self, status: MoveStatus, note: str = ""):
        super().__init__(note)
        self.status = status
        self.note = note


def _unit2(v) -> Optional[np.ndarray]:
    v = np.asarray(v, dtype=float).reshape(-1)[:2]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def reachable_pull_distance(arms: ArmPair, arm: int, start_xy: np.ndarray, direction: np.ndarray,
                            z: float, distance: float, step: float = 0.002) -> float:
    """Largest d <= distance such that every point start + t*direction (t <= d) at height z is reachable."""
    best = 0.0
    n = int(np.ceil(distance / step))
    for k in range(1, n + 1):
        d = min(k * step, distance)
        q = np.array([*(start_xy + d * direction), z])
        if not arms.can_reach(arm, q):
            break
        best = d
    return best


def execute_move(arms: ArmPair, move: Move, ctrl: ControlConfig,
                 step_callback: Optional[StepCallback] = None, *,
                 force_confirm_samples: int = 2, backoff: float = 0.01, tare: bool = True,
                 tare_samples: int = 3, min_pull: float = 0.03,
                 position_tolerance: float = 0.001, lower_force_limit: float = 2.0) -> MoveResult:
    """Run one move on `arms`.

    Ordinary hardware/simulator exceptions become ERROR results. A `SafetyStop`
    (hard limit tripped; the hardware has already stopped and opened its
    grippers) and BaseExceptions such as KeyboardInterrupt are re-raised after
    the best-effort cleanup, so the caller and the operator always see them.

    Every gripper that was asked to grasp is released before returning, on
    every other path (success, force stop, slip, failed grasp, exception).
    """
    ws = arms.workspace
    dt = float(arms.control_period)
    position_tolerance = max(float(position_tolerance), float(getattr(arms, "position_tolerance", 0.0)))
    pending: Optional[BaseException] = None  # re-raised after cleanup
    notes: list[str] = []
    result = MoveResult(move=move, status=MoveStatus.ERROR)

    # ------------------------------------------------ validate & reach ----
    direction = _unit2(move.direction)
    pull_arm = int(move.pull.arm)
    anchor_arm = int(move.anchor.arm) if move.anchor is not None else None
    if direction is None or move.distance <= 0 or move.speed <= 0:
        result.notes = "invalid move (zero direction, distance or speed)"
        return result
    if anchor_arm is not None and anchor_arm == pull_arm:
        result.notes = "invalid move: anchor and pull use the same arm"
        return result
    pull_xy = np.asarray(move.pull.xy, dtype=float)[:2]
    lift = float(np.clip(move.lift, 0.0, ws.max_lift))
    if lift < move.lift:
        notes.append(f"lift clipped to {lift:.3f} m")
    if not arms.can_reach(pull_arm, pull_xy):
        result.status, result.notes = MoveStatus.UNREACHABLE, "pull grasp point out of reach"
        return result
    if anchor_arm is not None and not arms.can_reach(anchor_arm, np.asarray(move.anchor.xy, float)[:2]):
        result.status, result.notes = MoveStatus.UNREACHABLE, "anchor grasp point out of reach"
        return result
    distance = float(move.distance)
    reach_d = reachable_pull_distance(arms, pull_arm, pull_xy, direction, lift, distance)
    if reach_d < distance - 1e-9:
        if reach_d >= min_pull:
            notes.append(f"pull truncated by reach: {distance:.3f} -> {reach_d:.3f} m")
            distance = reach_d
        else:
            result.status = MoveStatus.UNREACHABLE
            result.notes = f"pull end point out of reach (reachable {reach_d:.3f} m < {min_pull:.3f} m)"
            return result

    # ------------------------------------------------------ execution ----
    grasped: list[int] = []  # arms asked to grasp, in order
    tares = {}
    steps: list[PullStep] = []
    peak = 0.0
    over_count = 0
    start_xy = pull_xy.copy()
    status = MoveStatus.COMPLETED
    z_table = 0.0

    def tension(arm: Optional[int]) -> float:
        if arm is None:
            return 0.0
        f = np.asarray(arms.read_force(arm).vector, dtype=float)
        return float(np.linalg.norm(f - tares.get(arm, 0.0)))

    def control_step(arm_target: np.ndarray, speed: float) -> None:
        nonlocal peak, over_count
        arms.step_toward(pull_arm, arm_target, speed)
        t_pull, t_anchor = tension(pull_arm), tension(anchor_arm)
        peak = max(peak, t_pull, t_anchor)
        i = len(steps)
        steps.append(PullStep(time=i * dt, gripper_pos=np.asarray(arms.gripper_position(pull_arm), float).copy(),
                              tension=t_pull, anchor_tension=t_anchor))
        if step_callback is not None:
            step_callback(arms, i)
        if not arms.healthy():
            raise _Stop(MoveStatus.ERROR, "hardware/simulation unhealthy")
        for a in (pull_arm, anchor_arm):
            if a is not None and not arms.is_holding(a):
                raise _Stop(MoveStatus.SLIP, f"rope slipped out of arm {a}")
        if max(t_pull, t_anchor) > ctrl.force_limit:
            over_count += 1
        else:
            over_count = 0
        if ctrl.use_force_feedback and over_count >= force_confirm_samples:
            raise _Stop(MoveStatus.FORCE_LIMIT,
                        f"tension {max(t_pull, t_anchor):.2f} N > {ctrl.force_limit:.2f} N")

    def pulled() -> float:
        pos = np.asarray(arms.gripper_position(pull_arm), float)
        return max(0.0, float(np.dot(pos[:2] - start_xy, direction)))

    try:
        # ---- grasp: anchor first, then pull arm
        for arm, spec in ((anchor_arm, move.anchor), (pull_arm, move.pull)):
            if arm is None:
                continue
            grasped.append(arm)
            out = arms.grasp(arm, np.asarray(spec.xy, float)[:2], yaw=spec.yaw, z=spec.z)
            if not out.success:
                raise _Stop(MoveStatus.GRASP_FAILED, f"arm {arm} grasp failed: {out.reason}")
        p0 = np.asarray(arms.gripper_position(pull_arm), float)
        z_table = float(p0[2])
        start_xy = p0[:2].copy()

        # ---- tare
        if tare:
            acc = {a: np.zeros(3) for a in grasped}
            for _ in range(max(1, tare_samples)):
                arms.hold()
                for a in grasped:
                    acc[a] += np.asarray(arms.read_force(a).vector, float)
            tares = {a: v / max(1, tare_samples) for a, v in acc.items()}
            if not arms.healthy():
                raise _Stop(MoveStatus.ERROR, "hardware/simulation unhealthy")
            for a in grasped:
                if not arms.is_holding(a):
                    raise _Stop(MoveStatus.SLIP, f"rope slipped out of arm {a} before lifting")

        # ---- lift
        lift_target = np.array([*start_xy, min(z_table + lift, ws.max_lift)])
        max_lift_steps = int(np.ceil(lift / (move.speed * dt))) * 3 + 20
        for _ in range(max_lift_steps):
            if np.linalg.norm(np.asarray(arms.gripper_position(pull_arm), float) - lift_target) <= position_tolerance:
                break
            control_step(lift_target, move.speed)

        # ---- pull
        end_target = np.array([*(start_xy + distance * direction), lift_target[2]])
        max_pull_steps = int(np.ceil(distance / (move.speed * dt))) * 2 + 50
        k = 0
        while pulled() < distance - position_tolerance:
            if k >= max_pull_steps:
                raise _Stop(MoveStatus.ERROR, "pull stalled (gripper did not reach the target)")
            control_step(end_target, move.speed)
            k += 1
    except _Stop as stop:
        status = stop.status
        notes.append(stop.note)
    except SafetyStop as exc:
        status, pending = MoveStatus.ERROR, exc
        notes.append(f"safety stop: {exc}")
    except Exception as exc:  # hardware driver / simulator fault
        status = MoveStatus.ERROR
        notes.append(f"exception: {type(exc).__name__}: {exc}")
    except BaseException as exc:  # KeyboardInterrupt etc.: stop NOW (no cleanup motion), then re-raise
        status, pending = MoveStatus.ERROR, exc
        notes.append(f"interrupted: {type(exc).__name__}")
        stop = getattr(arms, "emergency_stop", None)
        if stop is not None:
            stop(f"interrupted: {type(exc).__name__}")  # latches: the cleanup below then moves nothing

    # ---------------------------------------------- distance, lower, release
    try:
        if pull_arm in grasped and status not in (MoveStatus.GRASP_FAILED,):
            result.distance_pulled = pulled()
    except Exception:
        pass
    try:
        if (pending is None and pull_arm in grasped and status in (MoveStatus.COMPLETED, MoveStatus.FORCE_LIMIT)
                and arms.healthy() and arms.is_holding(pull_arm)):
            pos = np.asarray(arms.gripper_position(pull_arm), float)
            xy = pos[:2] - (backoff * direction if status == MoveStatus.FORCE_LIMIT else 0.0)
            target = np.array([*xy, z_table])
            if status == MoveStatus.FORCE_LIMIT and backoff > 0:
                notes.append(f"backed off {backoff:.3f} m before release")
            n_max = int(np.ceil((lift + backoff) / (move.speed * dt))) * 3 + 20
            t_min = max(tension(pull_arm), tension(anchor_arm))
            for _ in range(n_max):
                if np.linalg.norm(np.asarray(arms.gripper_position(pull_arm), float) - target) <= position_tolerance:
                    break
                arms.step_toward(pull_arm, target, move.speed)
                t_low = max(tension(pull_arm), tension(anchor_arm))
                peak = max(peak, t_low)
                t_min = min(t_min, t_low)
                if t_low - t_min > lower_force_limit:
                    # The held point is being pressed onto another strand: stop
                    # descending here and let the gripper open (guarded placement).
                    notes.append(f"lowering stopped at {t_low:.1f} N")
                    break
    except SafetyStop as exc:
        pending = pending or exc
        notes.append(f"safety stop while lowering: {exc}")
    except Exception as exc:
        notes.append(f"lowering failed: {type(exc).__name__}: {exc}")
    # Pull arm first: the pulled strand relaxes while the anchor still pins the knot.
    for arm in sorted(grasped, key=lambda a: a != pull_arm):
        try:
            arms.release(arm)
        except SafetyStop as exc:
            pending = pending or exc
            status = MoveStatus.ERROR
        except Exception as exc:
            notes.append(f"release arm {arm} failed: {type(exc).__name__}: {exc}")
            status = MoveStatus.ERROR
    if grasped and pending is None:
        try:
            for _ in range(int(round(ctrl.settle_time / dt))):
                arms.hold()
        except SafetyStop as exc:
            pending = exc
            status = MoveStatus.ERROR
        except Exception as exc:
            notes.append(f"settle failed: {type(exc).__name__}: {exc}")
            status = MoveStatus.ERROR

    result.status = status
    result.peak_tension = float(peak)
    result.steps = steps
    result.notes = "; ".join(n for n in notes if n)
    if pending is not None:
        try:
            pending.move_result = result  # so the caller can still log the move that tripped
        except AttributeError:
            pass
        raise pending
    return result
