"""Episode loop: observe -> decide -> move, until done or out of budget.

    result = run_episode(arms, perception, planner, config, is_done=my_check)

* `is_done(obs) -> bool` decides termination. The knot check is a separate
  module, so it is injected; the default is "no crossings in the observed
  diagram". `EpisodeResult.success` is this judgement on the final
  observation, NOT ground truth (evaluation computes that separately).
* An invalid observation is re-captured up to `capture_retries` (2) more times
  (with a few `hold()` periods in between); if it stays invalid the episode
  ends with termination "error".
* The first candidate from `planner.propose(obs, history)` is executed. If it
  comes back UNREACHABLE (rope untouched) the next candidate of the same
  proposal is tried without re-observing. UNREACHABLE results are kept in
  `results` and `history` (so the planner blocks them) but do not count
  toward `n_moves` / `max_moves`.
* An ERROR result (simulator unstable / hardware fault) ends the episode with
  termination "error" if `arms.healthy()` is still False after the move's
  release and settle, or after `max_errors` (3) ERROR results in a row.
  Otherwise it counts as a failed move (the planner blocks it) and the loop
  goes on.
* `config.control.use_force_feedback` selects force-guarded or open-loop
  pulls; the planner is the same in both modes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from knotbot.config import Config
from knotbot.control.pull_controller import execute_move
from knotbot.core.types import MoveResult, MoveStatus, Observation
from knotbot.hardware.base import ArmPair
from knotbot.perception.base import Perception
from knotbot.planner.recovery import recovery_move

IsDone = Callable[[Observation], bool]
OnMove = Callable[[int, Observation, MoveResult, ArmPair], None]


def no_crossings(obs: Observation) -> bool:
    """Default done check: a valid observation with zero crossings."""
    return bool(obs.valid and len(obs.diagram.crossings) == 0)


@dataclass
class EpisodeResult:
    success: bool  # is_done() on the final observation (not ground truth)
    n_moves: int  # executed moves that touched the rope (UNREACHABLE excluded)
    results: list[MoveResult] = field(default_factory=list)  # every attempted move, in order
    n_observations: int = 0  # perception calls, including re-captures
    termination: str = ""  # "done" | "max_moves" | "no_candidates" | "error"
    final_observation: Optional[Observation] = None
    notes: str = ""


def _observe(arms: ArmPair, perception: Perception, retries: int, counter: list[int],
             hold_between: int = 5) -> Observation:
    obs = None
    for attempt in range(retries + 1):
        if attempt > 0:
            for _ in range(hold_between):
                arms.hold()
        frame = arms.capture()
        obs = perception.perceive(frame)
        counter[0] += 1
        counter.append(frame)  # keep only the latest frame (for recovery moves)
        del counter[1:-1]
        if obs.valid:
            return obs
    return obs


def run_episode(arms: ArmPair, perception: Perception, planner: Any, config: Config,
                is_done: Optional[IsDone] = None, on_move: Optional[OnMove] = None,
                max_moves: Optional[int] = None, *, capture_retries: int = 2,
                step_callback=None, max_errors: int = 3,
                max_recoveries: int = 3) -> EpisodeResult:
    """Run one untying episode. `planner` needs `propose(obs, history) -> list[Move]`."""
    is_done = is_done or no_crossings
    max_moves = config.control.max_moves if max_moves is None else int(max_moves)
    history: list[MoveResult] = []
    counter = [0]
    n_moves = 0
    move_index = 0  # index passed to on_move (counts every attempt)
    obs: Optional[Observation] = None
    termination, notes = "", ""
    n_errors = 0
    n_recover = 0

    try:
        while True:
            obs = _observe(arms, perception, capture_retries, counter)
            if not obs.valid:
                # Recapturing a static scene gives the same answer, so change the
                # scene: lift the top strand aside (mask + depth only), then look again.
                move = None
                if n_recover < max_recoveries and n_moves < max_moves:
                    frame = counter[-1]
                    rough = getattr(perception, "rough_rope_points", None)
                    move = recovery_move(rough(frame) if rough else None, config, attempt=n_recover)
                if move is None:
                    termination, notes = "error", f"perception invalid after {capture_retries + 1} captures: {obs.notes}"
                    break
                result = execute_move(arms, move, config.control, step_callback)
                history.append(result)
                if on_move is not None:
                    on_move(move_index, obs, result, arms)
                move_index += 1
                n_recover += 1
                if result.status != MoveStatus.UNREACHABLE:
                    n_moves += 1
                if result.status == MoveStatus.ERROR and not arms.healthy():
                    termination, notes = "error", result.notes
                    break
                continue
            n_recover = 0
            if is_done(obs):
                termination = "done"
                break
            if n_moves >= max_moves:
                termination = "max_moves"
                break
            moves = planner.propose(obs, history)
            if not moves:
                termination = "no_candidates"
                break
            touched = False
            for move in moves:
                result = execute_move(arms, move, config.control, step_callback)
                history.append(result)
                if on_move is not None:
                    on_move(move_index, obs, result, arms)
                move_index += 1
                if result.status != MoveStatus.UNREACHABLE:
                    touched = True
                    n_moves += 1
                    break
            if not touched:
                termination, notes = "no_candidates", "every candidate was unreachable"
                break
            if history[-1].status == MoveStatus.ERROR:
                n_errors += 1
                # A transient fault (e.g. a brief simulated contact penetration)
                # that has cleared is treated as a failed move; persistent or
                # repeated faults end the episode.
                if not arms.healthy() or n_errors >= max_errors:
                    termination, notes = "error", history[-1].notes
                    break
            else:
                n_errors = 0
    except Exception as exc:  # perception / planner crash: report, do not hide
        termination, notes = "error", f"exception: {type(exc).__name__}: {exc}"

    success = bool(termination == "done")
    return EpisodeResult(success=success, n_moves=n_moves, results=history, n_observations=counter[0],
                         termination=termination, final_observation=obs, notes=notes)
