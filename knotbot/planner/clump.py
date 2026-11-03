"""Clump-pulling untying method: pull strands on the knot, let force decide.

The camera only finds the clump (where rope lies on rope), graspable points on
it, and the two rope ends. It never traces the rope or builds a knot diagram.

Loop
----
1. Look (`perception.clump_view.clump_view`).
2. If the camera sees at most 2 crossing spots and both rope ends, the rope may
   be untied: a knot cannot be drawn with fewer than 3 crossings. Confirm
   physically with the end-pull test (`control.end_pull`): grab both ends and
   pull them apart. If the ends separate to nearly the rope length without the
   force limit tripping, the rope is untied and the episode ends.
3. Otherwise pull one strand on the clump: grasp a point near the clump center
   (strands lying on top first), lift it, and pull it outward from the clump
   center under the force limit (`control.pull_controller.execute_move`).
4. If a pull stops at the force limit before the rope moved `stuck_distance`,
   that strand "doesn't budge": block that spot and direction and pick a
   different strand or direction next time.

Without force feedback the same loop runs, but pulls are open loop to their
full distance and the end-pull test has no tension limit (a knot then shows up
as the rope slipping out of a gripper).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from knotbot.config import Config, arm_can_reach
from knotbot.core.types import GraspSpec, Move, MoveResult, MoveStatus


@dataclass
class ClumpParams:
    grasp_radius: float = 0.06  # m, grasp candidates within this distance of the clump center
    cell: float = 0.015  # m, at most one grasp candidate per grid cell (its highest point)
    pull_distance: float = 0.08  # m
    lift: float = 0.03  # m
    stuck_distance: float = 0.02  # m, force stop before moving this far means "doesn't budge"
    block_radius: float = 0.015  # m, a blocked spot covers grasps this close ...
    block_angle_deg: float = 40.0  # ... pulled within this angle of the blocked direction
    turn_angles_deg: tuple = (0.0, 60.0, -60.0, 120.0, -120.0)  # tried in order per spot
    max_crossings_for_test: int = 2  # at most this many crossing spots -> try the end-pull test
    end_test_fraction: float = 0.93  # ends must separate this far (fraction of rope length); a tight
    # overhand uses ~0.10-0.13 m of a 0.8 m rope, so a knotted rope cannot reach 0.93 L
    max_failed_end_tests: int = 2  # consecutive failed end-pull tests before pulling strands again


@dataclass
class Block:
    xy: np.ndarray
    direction: np.ndarray


class ClumpPlanner:
    """Chooses which strand to pull. Holds the memory of strands that didn't budge."""

    def __init__(self, config: Config, params: Optional[ClumpParams] = None):
        self.cfg = config
        self.p = params or ClumpParams()
        self.blocks: list[Block] = []
        self._seen = 0

    def reset(self) -> None:
        self.blocks.clear()
        self._seen = 0

    def clump_center(self, view) -> np.ndarray:
        if view.crossing_spots:
            xy = np.array([s[0] for s in view.crossing_spots])
            w = np.array([s[1] for s in view.crossing_spots])
            return (xy * w[:, None]).sum(axis=0) / w.sum()
        return view.points[:, :2].mean(axis=0)

    def ingest(self, history: list[MoveResult]) -> None:
        """Block strands that didn't budge (or could not be held)."""
        for r in history[self._seen:]:
            stuck = r.status == MoveStatus.FORCE_LIMIT and r.distance_pulled < self.p.stuck_distance
            failed = r.status in (MoveStatus.SLIP, MoveStatus.GRASP_FAILED, MoveStatus.ERROR)
            if stuck or failed:
                self.blocks.append(Block(np.asarray(r.move.pull.xy, float), np.asarray(r.move.direction, float)))
        self._seen = len(history)

    def is_blocked(self, xy: np.ndarray, direction: np.ndarray) -> bool:
        cos_lim = np.cos(np.deg2rad(self.p.block_angle_deg))
        return any(np.linalg.norm(xy - b.xy) < self.p.block_radius and float(direction @ b.direction) > cos_lim
                   for b in self.blocks)

    def propose(self, view, history: list[MoveResult]) -> list[Move]:
        """Ranked strand pulls on the clump (best first)."""
        self.ingest(history)
        if view.points is None or len(view.points) < 10:
            return []
        p, ws = self.p, self.cfg.workspace
        center = self.clump_center(view)
        pts = view.points
        near = pts[np.linalg.norm(pts[:, :2] - center, axis=1) < p.grasp_radius]
        cells: dict = {}
        for q in near:
            key = (int(np.floor(q[0] / p.cell)), int(np.floor(q[1] / p.cell)))
            if key not in cells or q[2] > cells[key][2]:
                cells[key] = q
        (x0, x1), (y0, y1) = ws.table_bounds
        moves: list[Move] = []
        for q in sorted(cells.values(), key=lambda q: -q[2]):  # top strands first
            xy = q[:2].copy()
            out = xy - center
            n = np.linalg.norm(out)
            out = out / n if n > 0.005 else np.array([1.0, 0.0])
            for a in np.deg2rad(p.turn_angles_deg):
                c, s = np.cos(a), np.sin(a)
                d = np.array([c * out[0] - s * out[1], s * out[0] + c * out[1]])
                if self.is_blocked(xy, d):
                    continue
                end = xy + d * p.pull_distance
                if not (x0 <= end[0] <= x1 and y0 <= end[1] <= y1):
                    continue
                arm = next((k for k in (0, 1) if arm_can_reach(ws, k, xy) and arm_can_reach(ws, k, end)), None)
                if arm is None:
                    continue
                moves.append(Move(pull=GraspSpec(xy=xy, s=0.0, arm=arm), direction=d, distance=p.pull_distance,
                                  lift=min(p.lift, ws.max_lift), anchor=None, speed=self.cfg.control.pull_speed,
                                  label=f"clump:h={1000 * q[2]:.0f}mm:turn={np.rad2deg(a):+.0f}"))
                break  # best untried direction for this spot
        if not moves and self.blocks:
            # Everything nearby is blocked: the rope has changed since; forget the oldest half.
            self.blocks = self.blocks[len(self.blocks) // 2:]
        return moves


@dataclass
class ClumpEpisodeResult:
    success: bool  # the robot's own judgement: an end-pull test passed
    n_moves: int  # strand pulls + end-pull tests that touched the rope
    results: list = field(default_factory=list)  # MoveResult per strand pull
    end_tests: list = field(default_factory=list)  # EndPullResult per end-pull test
    termination: str = ""  # "done" | "max_moves" | "no_candidates" | "error"
    notes: str = ""


def run_clump_episode(arms, perception, planner: ClumpPlanner, config: Config,
                      on_move: Optional[Callable] = None, on_end_test: Optional[Callable] = None,
                      step_callback=None, max_moves: Optional[int] = None) -> ClumpEpisodeResult:
    """Look -> (end-pull test | strand pull) -> repeat, until an end-pull test passes."""
    from knotbot.control.end_pull import end_pull_test
    from knotbot.control.pull_controller import execute_move
    from knotbot.perception.clump_view import clump_view

    max_moves = config.control.max_moves if max_moves is None else int(max_moves)
    out = ClumpEpisodeResult(False, 0)
    idle = 0  # consecutive looks without touching the rope
    failed_tests = 0
    move_index = 0
    while True:
        if out.n_moves >= max_moves:
            out.termination = "max_moves"
            return out
        view = clump_view(perception, arms.capture())
        if not view.valid:
            idle += 1
            if idle > 2:
                out.termination, out.notes = "error", view.notes
                return out
            continue

        if (view.n_crossings <= planner.p.max_crossings_for_test and len(view.ends) == 2
                and failed_tests < planner.p.max_failed_end_tests):
            test = end_pull_test(arms, view.ends, config.control, config.rope.length, config.rope.radius,
                                 target_fraction=planner.p.end_test_fraction, step_callback=step_callback)
            out.end_tests.append(test)
            if on_end_test is not None:
                on_end_test(len(out.end_tests) - 1, test, arms)
            if test.status not in ("unreachable",):
                out.n_moves += 1
            if test.untied:
                out.success, out.termination = True, "done"
                return out
            failed_tests += 1
            if not arms.healthy():
                out.termination, out.notes = "error", "unhealthy after end-pull test"
                return out
            continue

        moves = planner.propose(view, out.results)
        touched = False
        for move in moves:
            result = execute_move(arms, move, config.control, step_callback)
            out.results.append(result)
            if on_move is not None:
                on_move(move_index, None, result, arms)
            move_index += 1
            if result.status != MoveStatus.UNREACHABLE:
                touched = True
                out.n_moves += 1
                failed_tests = 0  # the rope changed: allow end-pull tests again
                break
        idle = 0 if touched else idle + 1
        if idle > 2:
            out.termination, out.notes = "no_candidates", "no reachable, unblocked strand to pull"
            return out
        if not arms.healthy():
            out.termination, out.notes = "error", "simulation/hardware unhealthy"
            return out
