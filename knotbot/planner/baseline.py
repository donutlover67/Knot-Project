"""Baseline planner: "undo the last tuck", with blocking after failed moves.

Usage::

    planner = BaselinePlanner(config)
    moves = planner.propose(obs, history)   # ranked, best first; [] = nothing to do

`history` is the list of `MoveResult`s of the current episode, oldest first.
The planner reads the entries it has not seen yet and

* blocks the geometric candidate behind every FORCE_LIMIT, SLIP,
  GRASP_FAILED or UNREACHABLE result ("stop and choose a different move"),
* blocks a COMPLETED move that made no progress (crossing count did not drop
  and the free tails did not get shorter by >= 2 cm between the observation
  before and the observation after it), so the same move is not repeated.

A block is a (kind, grasp xy, pull direction) triple. A new candidate matches
a block if it has the same kind, its grasp is within `block_radius` (2 cm) and
its direction within `block_angle_deg` (20 deg). The match is geometric, so
it survives the rope moving a little and a flipped centerline orientation.
Anchored and unanchored variants of a blocked pull are both blocked. Blocks
expire after `block_ttl` executed moves.

After two FORCE_LIMIT / SLIP results in a row of non-loosen moves, the
"loosen" moves (open the loop outward from the knot centroid) are ranked first
for one move: repeated force stops suggest the knot is cinching rather than
sliding. Any loosen attempt resets the count, so tuck moves come back next.

The planner never uses force data itself: the same planner runs with and
without force feedback; only the pull controller differs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from knotbot.config import Config
from knotbot.core.types import Diagram, Move, MoveResult, MoveStatus, Observation
from knotbot.planner.candidates import (
    Candidate,
    PlannerParams,
    angle_deg,
    end_tucks,
    is_knot_pattern,
    loosen_candidates,
    recenter_candidates,
    spread_candidates,
    undo_tuck_candidates,
)

BLOCKING_STATUSES = (MoveStatus.FORCE_LIMIT, MoveStatus.SLIP, MoveStatus.GRASP_FAILED, MoveStatus.UNREACHABLE,
                     MoveStatus.ERROR)


@dataclass
class Block:
    kind: str
    xy: np.ndarray
    direction: np.ndarray
    created_at: int  # number of history entries when blocked
    reason: str


def move_kind(move: Move) -> str:
    return move.label.split(":", 1)[0] if move.label else ""


def _progress_summary(d: Diagram) -> tuple[int, float]:
    return len(d.crossings), float(sum(t.tail_length for t in end_tucks(d)))


class BaselinePlanner:
    name = "baseline"
    loosen_after_failures: Optional[int] = None  # None: never boost loosen moves (they tightened in sim)
    last_resort_cost = 8.0
    max_recenters_in_row = 2

    def __init__(self, config: Config, params: Optional[PlannerParams] = None):
        self.config = config
        self.params = params or PlannerParams()
        self.blocks: list[Block] = []
        self.last_candidates: list[Candidate] = []  # for logs / visualization
        self._seen = 0
        self._last_summary: Optional[tuple[int, float]] = None

    def reset(self) -> None:
        self.blocks.clear()
        self.last_candidates = []
        self._seen = 0
        self._last_summary = None

    # ------------------------------------------------------------ blocks ----
    def block(self, move: Move, created_at: int, reason: str) -> None:
        self.blocks.append(Block(kind=move_kind(move), xy=np.asarray(move.pull.xy, float)[:2].copy(),
                                 direction=np.asarray(move.direction, float)[:2].copy(),
                                 created_at=created_at, reason=reason))

    def block_count(self, move: Move) -> int:
        p = self.params
        k = move_kind(move)
        return sum(1 for b in self.blocks
                   if b.kind == k and np.linalg.norm(np.asarray(move.pull.xy)[:2] - b.xy) <= p.block_radius
                   and angle_deg(move.direction, b.direction) <= p.block_angle_deg)

    def is_blocked(self, move: Move) -> bool:
        return self.block_count(move) > 0

    def _ingest(self, history: list[MoveResult], summary: Optional[tuple[int, float]]) -> None:
        if len(history) < self._seen:  # a new episode with the same planner object
            self.reset()
        new = history[self._seen:]
        n = len(history)
        for r in new:
            if r.status in BLOCKING_STATUSES:
                self.block(r.move, n, r.status.value)
        # The last new result is the one that touched the rope right before this observation.
        if new and new[-1].status == MoveStatus.COMPLETED and summary is not None and self._last_summary is not None:
            (n0, t0), (n1, t1) = self._last_summary, summary
            if not (n1 < n0 or t1 < t0 - 0.02):
                self.block(new[-1].move, n, "no_progress")
        self._seen = n
        self.blocks = [b for b in self.blocks if n - b.created_at < self.params.block_ttl]

    # ----------------------------------------------------------- propose ----
    def candidates(self, obs: Observation, recent_tension_failures: int = 0) -> list[Candidate]:
        """All candidates for this observation, ranked, blocks NOT applied.

        After `loosen_after_failures` (2) force stops / slips in a row the knot
        is probably cinching, so the loosen moves are ranked first.
        """
        d = obs.diagram
        n = len(d.crossings)
        if n == 0:
            return []
        cfg, p = self.config, self.params
        cands = undo_tuck_candidates(d, cfg, p)
        if is_knot_pattern(d):
            loosen = loosen_candidates(d, cfg, p)
            if self.loosen_after_failures is not None and recent_tension_failures >= self.loosen_after_failures:
                for c in loosen:
                    c.cost -= 10.0
            cands += loosen
            cands += spread_candidates(d, cfg, p, base_cost=self.last_resort_cost)
        else:
            # Not an overhand pattern: straightening is safe and fast for 1-2
            # crossings; with more crossings it may cinch a misread knot, so it
            # only comes after the tuck moves.
            cands += spread_candidates(d, cfg, p, base_cost=-1.0 if n <= 2 else 6.0)
        cands += recenter_candidates(d, cfg, p)
        cands.sort(key=lambda c: c.cost)
        return cands

    def propose(self, obs: Observation, history: list[MoveResult]) -> list[Move]:
        summary = _progress_summary(obs.diagram) if obs.valid else None
        self._ingest(history, summary)
        if not obs.valid:
            self.last_candidates = []
            return []
        self._last_summary = summary
        fails = 0
        for r in reversed(history):
            if r.status == MoveStatus.UNREACHABLE:
                continue
            if r.status not in (MoveStatus.FORCE_LIMIT, MoveStatus.SLIP) or move_kind(r.move) == "loosen":
                break  # a loosen attempt (any outcome) resets the count: back to tuck moves
            fails += 1
        all_cands = self.candidates(obs, fails)
        recent_recenters = 0
        for r in reversed(history):
            if move_kind(r.move) != "recenter":
                break
            recent_recenters += 1
        if recent_recenters >= self.max_recenters_in_row:
            for c in all_cands:
                if c.kind == "recenter":
                    c.cost += self.params.recenter_cost_idle
            all_cands.sort(key=lambda c: c.cost)
        cands = [c for c in all_cands if not self.is_blocked(c.move)]
        if not cands and all_cands:
            # Everything was tried recently. Never give up while crossings remain:
            # re-propose, least-often-blocked first (the rope has changed since).
            cands = sorted(all_cands, key=lambda c: (self.block_count(c.move), c.cost))
        self.last_candidates = cands[: self.params.max_candidates]
        return [c.move for c in self.last_candidates]
