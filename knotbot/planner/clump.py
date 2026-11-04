"""Clump-pulling untying method: pull strands on the knot, let force decide.

The camera only finds the clump (where rope lies on rope), graspable points on
it, and the two rope ends (`perception.clump_view`). It never traces the rope
or builds a knot diagram.

Loop (`run_clump_episode`)
--------------------------
1. Look.
2. If the camera sees at most `max_spots_for_test` crossing spots, each no
   bigger than one simple crossing, and both rope ends, the rope may be
   untied (a knot needs at least 3 crossings, and crossings that merged into
   one spot make that spot big). Confirm physically with the end-pull test
   (`control.end_pull`): grab both ends and pull them apart under
   `end_test_force_limit`. If the ends come apart AND the camera then sees no
   crossing spot at all, the rope is untied and the episode ends.
3. Otherwise pull one strand on the clump: grasp a point near the clump center
   (strands lying on top first), with the jaws across the rope, lift it, and
   pull it outward from the clump center under the force limit
   (`control.pull_controller.execute_move`).
4. "Doesn't budge": if a pull stops at the force limit before the rope moved
   `stuck_distance`, that strand is blocked (every direction) and the next
   pull uses a different strand. A slip blocks only that strand + direction.

After a failed end-pull test (which may have tightened the knot a little), at
least `pulls_between_tests` strand pulls happen before the next test, and at
most `max_failed_end_tests` ordinary failed tests are allowed per episode. A
separate bounded reserve (`max_clear_end_rechecks`, default one) can confirm later
progress when the camera sees zero crossing spots and both ends. The same force,
motion-budget, and post-pull camera checks still apply.

Without force feedback the same loop runs, but pulls are open loop to their
full distance and the end-pull test has no tension limit (a knot then shows up
as the rope slipping or the arms stalling, and the camera check still applies).

A `SafetyStop` from the hardware is never caught here: it ends the episode
and reaches the caller.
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
    block_radius: float = 0.015  # m, a blocked spot covers grasps this close
    block_angle_deg: float = 40.0  # a slip blocks directions within this angle
    turn_angles_deg: tuple = (0.0, 60.0, -60.0, 120.0, -120.0)  # tried in order per spot
    max_spots_for_test: int = 2  # try the end-pull test only with at most this many crossing spots ...
    single_crossing_max_area: float = 6.0e-4  # m^2, ... each no bigger than one simple crossing
    # (measured in sim on dev ropes: one crossing 3.4-5.2 cm^2; two merged crossings 6.7-16 cm^2)
    end_test_fraction: float = 0.93  # ends must separate this far (fraction of rope length); a tight
    # overhand uses ~0.10-0.13 m of a 0.8 m rope, so a knotted rope cannot reach 0.93 L
    end_test_force_limit: float = 3.0  # N, lower than strand pulls: a failed test must not cinch hard
    end_test_speed: float = 0.025  # m/s, slower than strand pulls: less force overshoot when a knot cinches
    pulls_between_tests: int = 2  # strand pulls required after a failed end-pull test
    max_failed_end_tests: int = 3  # ordinary attempts per episode
    max_clear_end_rechecks: int = 1  # reserved attempts after the failure cap, only with zero spots + two ends
    max_consecutive_errors: int = 3  # ERROR results in a row end the episode
    feed_r: float = 0.03  # m, loosening move: hold the rope this far from the knot center ...
    feed_push: float = 0.02  # m, ... and push it this far into the knot
    feed_force_limit: float = 5.0  # N, stop pushing above this (rope buckling / knot solid)
    feeds_at_start: int = 3  # loosening moves before strand pulls when the knot looks tight
    feed_after_stuck: int = 3  # strand pulls in a row that did not budge -> another loosening move
    max_feeds: int = 0  # per episode. Off by default: on 12 tight dev knots it did not measurably help
    # (10/12 with, 11/12 without, 40-move budget), and it needs the grippers to work close together.
    tight_spread: float = 0.04  # m, crossing spots all within this of each other -> tight knot
    anchored: bool = True  # hold the knot with the other arm while pulling a strand (a tight knot
    # otherwise slides across the table as one lump instead of loosening)
    anchor_r_min: float = 0.025  # m, anchor on rope this far ...
    anchor_r_max: float = 0.08  # ... to this far from the clump center,
    anchor_min_cos: float = -0.3  # on the side opposite the pull (cos(angle to pull) at most this),
    anchor_min_sep: float = 0.05  # m, and at least this far from the pull grasp (two grippers)
    recenter_distance: float = 0.20  # m, longest drag toward the workspace middle in one move
    recenter_margin: float = 0.05  # m, drag an out-of-reach end this far past the reach limit
    expose_distance: float = 0.10  # m, drag of the only visible end, away from the clump
    separate_distance: float = 0.10  # m, drag one end away from the other when they are too close


@dataclass
class Block:
    xy: np.ndarray
    direction: Optional[np.ndarray]  # None: every direction at this spot


class ClumpPlanner:
    """Chooses which strand to pull. Remembers strands that didn't budge."""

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

    def _drag(self, view, xy: np.ndarray, direction: np.ndarray, distance: float, label: str,
              arm: Optional[int] = None) -> Optional[Move]:
        from knotbot.perception.clump_view import grasp_pose

        ws = self.cfg.workspace
        (x0, x1), (y0, y1) = ws.table_bounds
        direction = direction / np.linalg.norm(direction)
        if self.is_blocked(np.asarray(xy, float), direction):
            return None
        end = xy + direction * distance
        if not (x0 <= end[0] <= x1 and y0 <= end[1] <= y1):
            return None
        arms_ok = [a for a in ((arm,) if arm is not None else (0, 1))
                   if arm_can_reach(ws, a, xy) and arm_can_reach(ws, a, end)]
        if not arms_ok:
            return None
        a = min(arms_ok, key=lambda k: np.linalg.norm(xy - np.asarray(ws.arm_bases[k])))
        yaw, z = grasp_pose(view, xy)
        return Move(pull=GraspSpec(xy=np.asarray(xy, float).copy(), s=0.0, arm=a, yaw=yaw, z=z), direction=direction,
                    distance=float(distance), lift=min(self.p.lift, ws.max_lift), anchor=None,
                    speed=self.cfg.control.pull_speed, label=label)

    def recenter_move(self, view) -> Optional[Move]:
        """Bring the rope ends within reach of both arms (used when the end-pull test can't reach).

        If an end is out of reach of the arm on the far side, the near arm drags
        that end toward the far side just far enough (plus a margin). Otherwise
        the rope's middle is dragged toward the middle of the workspace.
        """
        if not view.valid or len(view.points) < 10:
            return None
        ws = self.cfg.workspace
        bases = [np.asarray(b, float) for b in ws.arm_bases]
        options = []
        for e in view.ends:
            far = int(np.argmax([np.linalg.norm(e - b) for b in bases]))
            gap = float(np.linalg.norm(e - bases[far])) - ws.reach
            if gap > 0:
                d = min(gap + self.p.recenter_margin, self.p.recenter_distance)
                m = self._drag(view, e, bases[far] - e, d, "recenter:end", arm=1 - far)
                if m is not None:
                    options.append(m)
        if options:
            return min(options, key=lambda m: m.distance)
        mid = 0.5 * (bases[0] + bases[1])
        centroid = view.points[:, :2].mean(axis=0)
        dist = float(np.linalg.norm(mid - centroid))
        if dist < 0.03:
            return None
        k = int(np.argmin(np.linalg.norm(view.points[:, :2] - centroid, axis=1)))
        return self._drag(view, view.points[k, :2], mid - centroid, min(dist, self.p.recenter_distance),
                          "recenter:middle")

    def separate_ends_move(self, view) -> Optional[Move]:
        """Ends too close to grab both (or the paths would cross): drag one end away from the other."""
        if not view.valid or len(view.ends) != 2:
            return None
        e0, e1 = (np.asarray(e, float) for e in view.ends)
        options = [self._drag(view, a, a - b, self.p.separate_distance, "separate_ends") for a, b in ((e0, e1), (e1, e0))]
        options = [m for m in options if m is not None]
        return options[0] if options else None

    def expose_end_move(self, view) -> Optional[Move]:
        """Only one end visible: drag it away from the clump so the rope straightens and the
        hidden end comes out."""
        if not view.valid or len(view.ends) != 1:
            return None
        e = np.asarray(view.ends[0], float)
        away = e - self.clump_center(view)
        if np.linalg.norm(away) < 1e-3:
            return None
        return self._drag(view, e, away, self.p.expose_distance, "expose_end")

    def anchor_for(self, view, center: np.ndarray, grasp_xy: np.ndarray, direction: np.ndarray,
                   arm: int) -> Optional[GraspSpec]:
        """Where `arm` should hold the rope so a pull from `grasp_xy` along `direction` works the
        knot instead of dragging it: rope just outside the knot, on the opposite side."""
        from knotbot.perception.clump_view import grasp_pose

        p, ws = self.p, self.cfg.workspace
        pts = view.points
        rel = pts[:, :2] - center
        dist = np.linalg.norm(rel, axis=1)
        cos = (rel @ direction) / np.maximum(dist, 1e-9)
        ok = ((dist >= p.anchor_r_min) & (dist <= p.anchor_r_max) & (cos <= p.anchor_min_cos)
              & (np.linalg.norm(pts[:, :2] - grasp_xy, axis=1) >= p.anchor_min_sep)
              & (pts[:, 2] < 1.5 * self.cfg.rope.diameter))  # rope lying on the table, not on the knot
        idx = [i for i in np.nonzero(ok)[0] if arm_can_reach(ws, arm, pts[i, :2])]
        if not idx:
            return None
        # most opposite to the pull, then closest to the knot
        best = min(idx, key=lambda i: (round(float(cos[i]), 1), float(dist[i])))
        xy = pts[best, :2].copy()
        yaw, z = grasp_pose(view, xy)
        return GraspSpec(xy=xy, s=0.0, arm=arm, yaw=yaw, z=z)

    def knot_is_tight(self, view) -> bool:
        """Crossing spots bunched together (or merged into one big spot) = a tight, ball-like knot."""
        if not view.valid or not view.crossing_spots:
            return False
        xy = np.array([s_[0] for s_ in view.crossing_spots])
        spread = float(max(np.linalg.norm(a - b) for a in xy for b in xy))
        merged = any(area > self.p.single_crossing_max_area for _xy, area in view.crossing_spots)
        return spread < self.p.tight_spread or (len(view.crossing_spots) <= 2 and merged)

    def feed_points(self, view):
        """Two points where the rope leaves the knot on (nearly) opposite sides, for a loosening move.
        Returns (grasps (2, 2), yaws, center) or None."""
        from knotbot.perception.clump_view import grasp_pose

        p, ws = self.p, self.cfg.workspace
        center = self.clump_center(view)
        pts = view.points
        rel = pts[:, :2] - center
        dist = np.linalg.norm(rel, axis=1)
        ring = np.nonzero((np.abs(dist - p.feed_r) < 0.006) & (pts[:, 2] < 1.5 * self.cfg.rope.diameter))[0]
        if len(ring) < 4:
            return None
        ang = np.arctan2(rel[ring, 1], rel[ring, 0])
        order = np.argsort(ang)
        ring, ang = ring[order], ang[order]
        # group points into rope exits (gaps larger than ~25 degrees separate them)
        groups, cur = [], [0]
        for k in range(1, len(ring)):
            if ang[k] - ang[k - 1] > np.deg2rad(25):
                groups.append(cur)
                cur = []
            cur.append(k)
        groups.append(cur)
        if len(groups) > 1 and (ang[0] + 2 * np.pi - ang[-1]) <= np.deg2rad(25):  # wrap-around
            groups[0] = groups[-1] + groups[0]
            groups.pop()
        exits = [pts[ring[g], :2].mean(axis=0) for g in groups]
        best, best_sep = None, np.deg2rad(110)
        for i in range(len(exits)):
            for j in range(i + 1, len(exits)):
                u, v = exits[i] - center, exits[j] - center
                sep = float(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))
                if sep > best_sep:
                    pair = np.array([exits[i], exits[j]])
                    b0 = np.asarray(ws.arm_bases[0], float)
                    if np.linalg.norm(pair[1] - b0) < np.linalg.norm(pair[0] - b0):
                        pair = pair[::-1]
                    if arm_can_reach(ws, 0, pair[0]) and arm_can_reach(ws, 1, pair[1]):
                        best, best_sep = pair, sep
        if best is None:
            return None
        yaws = [grasp_pose(view, q)[0] for q in best]
        return best, yaws, center

    def wants_end_test(self, view) -> bool:
        """Geometry part of the end-test trigger (episode bookkeeping is in the loop)."""
        return (view.valid and len(view.ends) == 2 and view.n_crossings <= self.p.max_spots_for_test
                and all(area <= self.p.single_crossing_max_area for _xy, area in view.crossing_spots))

    def ingest(self, history: list[MoveResult]) -> None:
        """Block strands that didn't budge (or could not be held)."""
        for r in history[self._seen:]:
            xy = np.asarray(r.move.pull.xy, float)
            if r.status == MoveStatus.FORCE_LIMIT and r.distance_pulled < self.p.stuck_distance:
                self.blocks.append(Block(xy, None))  # doesn't budge: switch strand
            elif r.status in (MoveStatus.GRASP_FAILED, MoveStatus.ERROR):
                self.blocks.append(Block(xy, None))
            elif r.status == MoveStatus.SLIP:
                self.blocks.append(Block(xy, np.asarray(r.move.direction, float)))
        self._seen = len(history)

    def is_blocked(self, xy: np.ndarray, direction: np.ndarray) -> bool:
        cos_lim = np.cos(np.deg2rad(self.p.block_angle_deg))
        for b in self.blocks:
            if np.linalg.norm(xy - b.xy) < self.p.block_radius and (
                    b.direction is None or float(direction @ b.direction) > cos_lim):
                return True
        return False

    def propose(self, view, history: list[MoveResult]) -> list[Move]:
        """Ranked strand pulls on the clump (best first), at most one per spot."""
        from knotbot.perception.clump_view import grasp_pose

        self.ingest(history)
        if not view.valid or view.points is None or len(view.points) < 10:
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
            n = float(np.linalg.norm(out))
            out = out / n if n > 0.005 else np.array([1.0, 0.0])
            for a in np.deg2rad(p.turn_angles_deg):
                c, s = np.cos(a), np.sin(a)
                d = np.array([c * out[0] - s * out[1], s * out[0] + c * out[1]])
                if self.is_blocked(xy, d):
                    continue
                end = xy + d * p.pull_distance
                if not (x0 <= end[0] <= x1 and y0 <= end[1] <= y1):
                    continue
                arms_ok = [k for k in (0, 1) if arm_can_reach(ws, k, xy) and arm_can_reach(ws, k, end)]
                if not arms_ok:
                    continue
                arms_ok.sort(key=lambda k: np.linalg.norm(xy - np.asarray(ws.arm_bases[k])))
                arm, anchor = arms_ok[0], None
                if p.anchored:
                    for k in arms_ok:  # the other arm holds the knot; swap roles if that is what works
                        anchor = self.anchor_for(view, center, xy, d, 1 - k)
                        if anchor is not None:
                            arm = k
                            break
                    if anchor is None:
                        continue  # no safe anchor for this pull: try another direction or strand
                yaw, z = grasp_pose(view, xy, float(q[2]))
                moves.append(Move(pull=GraspSpec(xy=xy, s=0.0, arm=arm, yaw=yaw, z=z), direction=d,
                                  distance=p.pull_distance, lift=min(p.lift, ws.max_lift), anchor=anchor,
                                  speed=self.cfg.control.pull_speed,
                                  label=f"clump:h={1000 * q[2]:.0f}mm:turn={np.rad2deg(a):+.0f}"
                                        + (":anchored" if anchor is not None else "")))
                break  # best untried direction for this spot
        if not moves and p.anchored:
            # No anchored pull is possible. If the knot is outside the strip both arms can reach,
            # drag the knot into it first (a tight knot slides as one lump when one strand is
            # pulled). Otherwise fall back to unanchored pulls.
            both = arm_can_reach(ws, 0, center) and arm_can_reach(ws, 1, center)
            if not both:
                m = self.recenter_knot_move(view, center)
                if m is not None:
                    return [m]
            self.p.anchored = False
            try:
                moves = self.propose(view, history)
            finally:
                self.p.anchored = True
            return moves
        if not moves and self.blocks:
            # Everything nearby is blocked: the rope has changed since; forget the oldest half.
            self.blocks = self.blocks[len(self.blocks) // 2:]
        return moves

    def recenter_knot_move(self, view, center: np.ndarray) -> Optional[Move]:
        """Drag the knot toward the middle between the arm bases, where both arms can work on it."""
        ws = self.cfg.workspace
        mid = 0.5 * (np.asarray(ws.arm_bases[0], float) + np.asarray(ws.arm_bases[1], float))
        d = mid - center
        dist = float(np.linalg.norm(d))
        if dist < 0.02:
            return None
        pts = view.points
        near = np.linalg.norm(pts[:, :2] - center, axis=1) < 0.02
        if not near.any():
            return None
        k = np.nonzero(near)[0][int(np.argmax(pts[near, 2]))]  # top strand at the knot
        return self._drag(view, pts[k, :2], d, min(dist, self.p.recenter_distance), "recenter:knot")


@dataclass
class ClumpEpisodeResult:
    success: bool  # the robot's own judgement: end-pull test passed and the camera saw no crossing
    n_moves: int  # strand pulls + end-pull tests that touched the rope
    results: list = field(default_factory=list)  # MoveResult per strand pull
    end_tests: list = field(default_factory=list)  # EndPullResult per end-pull test
    feeds: list = field(default_factory=list)  # FeedResult per loosening move
    termination: str = ""  # "done" | "max_moves" | "no_candidates" | "error"
    notes: str = ""


def run_clump_episode(arms, perception, planner: ClumpPlanner, config: Config,
                      on_move: Optional[Callable] = None, on_end_test: Optional[Callable] = None,
                      step_callback=None, max_moves: Optional[int] = None,
                      on_feed: Optional[Callable] = None) -> ClumpEpisodeResult:
    """Look -> (end-pull test | strand pull) -> repeat, until the rope is confirmed untied."""
    from knotbot.control.end_pull import end_pull_test
    from knotbot.control.feed import feed_move
    from knotbot.control.pull_controller import execute_move
    from knotbot.perception.clump_view import clump_view

    p = planner.p
    max_moves = config.control.max_moves if max_moves is None else int(max_moves)
    out = ClumpEpisodeResult(False, 0)
    idle = 0  # consecutive looks without touching the rope
    errors = 0  # consecutive ERROR outcomes
    failed_tests = 0
    clear_end_rechecks = 0
    pulls_since_test = p.pulls_between_tests  # allow a test right away
    move_index = 0
    feeds = 0
    stuck_streak = 0  # strand pulls in a row that did not budge

    def _run_move(move: Move) -> bool:
        """Execute one move with logging; True if it touched the rope."""
        nonlocal move_index, errors, pulls_since_test, stuck_streak
        try:
            result = execute_move(arms, move, config.control, step_callback)
        except BaseException as exc:  # log the move that tripped, then let the stop through
            partial = getattr(exc, "move_result", None)
            if partial is not None:
                out.results.append(partial)
                if on_move is not None:
                    on_move(move_index, None, partial, arms)
            raise
        out.results.append(result)
        if on_move is not None:
            on_move(move_index, None, result, arms)
        move_index += 1
        if result.status == MoveStatus.UNREACHABLE:
            return False
        out.n_moves += 1
        pulls_since_test += 1
        errors = errors + 1 if result.status == MoveStatus.ERROR else 0
        stuck_streak = stuck_streak + 1 if (result.status == MoveStatus.FORCE_LIMIT
                                            and result.distance_pulled < p.stuck_distance) else 0
        return True

    while True:
        if out.n_moves >= max_moves:
            out.termination = "max_moves"
            return out
        if errors >= p.max_consecutive_errors:
            out.termination, out.notes = "error", f"{errors} errors in a row"
            return out
        view = clump_view(perception, arms.capture())
        if not view.valid:
            idle += 1
            if idle > 2:
                out.termination, out.notes = "error", view.notes
                return out
            continue
        planner.ingest(out.results)  # blocks must be current for every kind of move below

        # Earlier tests can consume the budget while the knot is still tied.
        # Keep a bounded opportunity to confirm later progress using camera evidence
        # only; a clear view never substitutes for the physical test below.
        clear_recheck = (failed_tests >= p.max_failed_end_tests
                         and clear_end_rechecks < p.max_clear_end_rechecks
                         and view.n_crossings == 0 and len(view.ends) == 2)
        if (planner.wants_end_test(view) and (failed_tests < p.max_failed_end_tests or clear_recheck)
                and pulls_since_test >= p.pulls_between_tests):
            try:
                test = end_pull_test(arms, view.ends, config.control, config.rope.length, config.rope.radius,
                                     target_fraction=p.end_test_fraction, force_limit=p.end_test_force_limit,
                                     end_yaws=view.end_yaws, speed=p.end_test_speed, step_callback=step_callback)
            except BaseException as exc:  # log the test that tripped, then let the stop through
                partial = getattr(exc, "end_pull_result", None)
                if partial is not None and on_end_test is not None:
                    on_end_test(len(out.end_tests), partial, arms)
                raise
            touched = test.status not in ("unreachable", "unsafe")
            if clear_recheck and touched and test.status != "grasp_failed":
                clear_end_rechecks += 1
            if test.untied:
                after = clump_view(perception, arms.capture())
                if not (after.valid and after.n_crossings == 0):
                    test.untied = False
                    test.status = "camera_disagrees"
                    test.notes = f"ends came apart but the camera still sees {after.n_crossings} crossing spot(s)"
            out.end_tests.append(test)
            if on_end_test is not None:
                on_end_test(len(out.end_tests) - 1, test, arms)
            if test.untied:
                out.n_moves += 1
                out.success, out.termination = True, "done"
                return out
            if touched:
                out.n_moves += 1
                # A missed grasp never tested whether a knot resists separation.
                # It still consumes a move and the retry spacing below, but not
                # the limited budget of potentially tightening physical tests.
                failed_tests += int(test.status != "grasp_failed")
                pulls_since_test = 0
                errors = errors + 1 if test.status == "error" else 0
                continue
            # Nothing was touched: fix the geometry first (ends out of reach -> drag across;
            # ends too close or paths crossing -> drag one end away), then test again.
            fix = planner.recenter_move(view) if test.status == "unreachable" else planner.separate_ends_move(view)
            if fix is not None and _run_move(fix):
                pulls_since_test = p.pulls_between_tests
            else:
                pulls_since_test = p.pulls_between_tests - 1  # one strand pull, then try again
            continue

        # Loosen a tight knot by pushing rope into it from both sides: a few times at the start,
        # and again whenever several strand pulls in a row did not budge.
        if feeds < p.max_feeds and planner.knot_is_tight(view) and (
                feeds < p.feeds_at_start or stuck_streak >= p.feed_after_stuck):
            fp = planner.feed_points(view)
            if fp is not None:
                grasps, yaws, center = fp
                fr = feed_move(arms, grasps, center, config.control, push=p.feed_push,
                               force_limit=p.feed_force_limit, yaws=yaws)
                feeds += 1
                out.feeds.append(fr)
                if on_feed is not None:
                    on_feed(len(out.feeds) - 1, fr, arms)
                if fr.status not in ("unreachable",):
                    out.n_moves += 1
                    stuck_streak = 0
                    pulls_since_test = p.pulls_between_tests
                    errors = errors + 1 if fr.status == "error" else 0
                    continue

        moves = planner.propose(view, out.results)
        if view.n_crossings <= p.max_spots_for_test and len(view.ends) == 1:
            expose = planner.expose_end_move(view)
            if expose is not None:
                moves = [expose] + moves
        touched = False
        for move in moves:
            if _run_move(move):
                touched = True
                break
        idle = 0 if touched else idle + 1
        if idle > 2:
            out.termination, out.notes = "no_candidates", "no reachable, unblocked strand to pull"
            return out

