"""Candidate move generation for untying one loose overhand knot.

Pure geometry on an observed `Diagram` (ordered centerline + crossings). No
hardware, no simulator: reachability is checked against `WorkspaceConfig`
with `knotbot.config.arm_can_reach`.

Vocabulary
----------
end "A" / "B"   the first / last point of the observed centerline. Perception
                orientation is arbitrary, so both ends are treated the same way
                through `sigma` (+1 for B: the tail lies toward increasing s;
                -1 for A: the tail lies toward decreasing s).
last pass       the crossing pass closest to a free end along the rope (arc
                length s_c). The tail from s_c to the end has gone through the
                loop ("the last tuck").
knot side       the side of a pass that faces the knot interior (away from the
                end), i.e. s < s_c for end B and s > s_c for end A.

Move kinds
----------
undo_tuck  grasp the rope a few cm on the knot side of the last pass, pull
           that point away from the crossing (lifted) by about the tail length,
           so the free end is drawn back through the loop. Optionally a second
           arm anchors the knot (on the partner strand of that crossing, or on
           the same strand beyond the previous pass) so rope feeds from the
           tail side instead of cinching the knot.
loosen     grasp the longest crossing-free arc inside the knot and pull it a
           few cm outward from the knot centroid to open the loop.
spread     anchor near one end, pull near the other end away from it, to
           straighten a rope whose crossings do not form a knot pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from knotbot.config import Config, WorkspaceConfig, arm_can_reach
from knotbot.core.types import Diagram, GraspSpec, Move


# ------------------------------------------------------------ parameters ----
@dataclass
class PlannerParams:
    """Tunable planner constants (all geometric guesses, uncalibrated)."""

    grasp_offsets: tuple = (0.04, 0.03, 0.055)  # m along rope, knot side of the last pass
    preferred_grasp_offset: float = 0.04
    direction_offsets_deg: tuple = (0.0, 30.0, -30.0, 60.0, -60.0)  # around the reversed tangent
    min_away_cos: float = 0.2  # direction must point away from the crossing: cos(angle) >= this
    pull_margin: float = 0.03  # m pulled beyond the tail length
    min_pull: float = 0.03  # m, shorter candidate pulls are dropped
    crossing_clearance_diam: float = 1.5  # grasp >= this many rope diameters from any crossing
    strand_clearance_diam: float = 1.2  # grasp >= this many diameters from any other strand
    strand_window: float = 0.03  # m of own rope (each side) ignored by the strand clearance test
    allow_top_strand: bool = True  # accept grasps next to lower strands (gripper takes the top one)
    top_margin_diam: float = 0.5  # ... if this strand is higher than all near strands by this
    anchor_offsets: tuple = (0.03, 0.045)  # m along the anchor strand
    anchor_slack_factor: float = 0.85  # rope between grippers may straighten to this fraction of its arc
    anchor_slack_margin: float = 0.01  # m
    gripper_min_sep: float = 0.035  # m, min xy distance between the two grippers (and pull path to anchor)
    lift_variants: tuple = (0.015, 0.05)  # extra lifts besides control.lift_height
    loosen_distances: tuple = (0.03, 0.05)
    loosen_arcs: int = 2  # how many longest interior arcs to try
    spread_end_offset: float = 0.03  # m from the rope end for spread grasps
    reach_step: float = 0.005  # m, line-search resolution for reachable pull distance
    table_margin: float = 0.0  # m, pulled point stays this far inside workspace.table_bounds
    max_candidates: int = 80
    # blocking ("stop and choose a different move")
    block_radius: float = 0.02  # m, grasp locations within this are "the same"
    block_angle_deg: float = 20.0  # directions within this are "the same"
    block_ttl: int = 6  # blocks expire after this many executed moves


@dataclass
class Candidate:
    move: Move
    cost: float
    kind: str  # "undo_tuck" | "loosen" | "spread"
    end: str = ""  # "A" | "B" | ""
    info: dict = field(default_factory=dict)


@dataclass
class EndTuck:
    """The last tuck at one free end."""

    end: str  # "A" or "B"
    sigma: int  # +1: tail toward increasing s (end B); -1: end A
    s_end: float
    s_c: float  # arc length of the last pass before the end
    crossing: int  # index of that crossing
    is_over: bool  # whether the tail strand is the over strand there
    s_prev: Optional[float]  # next pass further into the knot (None if only one pass)
    s_partner: float  # the other strand's arc length at that crossing
    tail_length: float


# --------------------------------------------------------------- helpers ----
def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)[:2]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros(2)


def rotate(v: np.ndarray, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a, b = unit(a), unit(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def end_tucks(d: Diagram) -> list[EndTuck]:
    """Last tuck at each free end (empty without crossings)."""
    passes = d.passes()
    if not passes:
        return []
    L = d.length
    out = []
    for end, sigma, idx_last, idx_prev in (("A", -1, 0, 1), ("B", +1, -1, -2)):
        s_c, ci, is_over = passes[idx_last]
        s_prev = passes[idx_prev][0] if len(passes) > 1 else None
        c = d.crossings[ci]
        s_partner = c.under_s if is_over else c.over_s
        s_end = 0.0 if end == "A" else L
        out.append(EndTuck(end=end, sigma=sigma, s_end=s_end, s_c=s_c, crossing=ci, is_over=is_over,
                           s_prev=s_prev, s_partner=s_partner, tail_length=abs(s_end - s_c)))
    return out


def is_alternating(d: Diagram) -> bool:
    """True if the over/under passes alternate along the rope (true for a reduced overhand diagram)."""
    passes = d.passes()
    return all(passes[i][2] != passes[i + 1][2] for i in range(len(passes) - 1))


def is_knot_pattern(d: Diagram) -> bool:
    """Crossing pattern of a (possibly loose) overhand: >= 3 crossings, alternating along the rope."""
    return len(d.crossings) >= 3 and is_alternating(d)


def knot_centroid(d: Diagram) -> np.ndarray:
    if d.crossings:
        return np.mean([c.point for c in d.crossings], axis=0)
    return d.centerline[:, :2].mean(axis=0)


def grasp_clear(d: Diagram, s: float, rope_diameter: float, p: PlannerParams) -> bool:
    """Can a gripper pick exactly this strand at arc length s?

    Strict rule (``p.allow_top_strand`` False): the point is >= crossing_clearance
    diameters from every crossing and >= strand_clearance diameters from every
    other strand. Relaxed rule (default): other strands may lie closer, as long
    as this strand is clearly ON TOP of all of them (z higher by
    ``top_margin_diam`` diameters), because a gripper closing from above takes the
    top strand. This is what makes grasps possible in compact (settled) knots.
    """
    if s <= 0.0 or s >= d.length:
        return False
    pt = d.point_at(s)
    xy = pt[:2]
    far = np.abs(d.arc_length - s) > p.strand_window
    if not p.allow_top_strand:
        for c in d.crossings:
            if np.linalg.norm(c.point - xy) < p.crossing_clearance_diam * rope_diameter:
                return False
        if np.any(far):
            dist = np.linalg.norm(d.centerline[far, :2] - xy, axis=1)
            if float(dist.min()) < p.strand_clearance_diam * rope_diameter:
                return False
        return True
    if not np.any(far):
        return True
    dist = np.linalg.norm(d.centerline[far, :2] - xy, axis=1)
    near = dist < p.strand_clearance_diam * rope_diameter
    if not np.any(near):
        return True
    return bool(pt[2] - d.centerline[far][near, 2].max() >= p.top_margin_diam * rope_diameter)


def in_table(ws: WorkspaceConfig, xy: np.ndarray, margin: float = 0.0) -> bool:
    (x0, x1), (y0, y1) = ws.table_bounds
    return x0 + margin <= xy[0] <= x1 - margin and y0 + margin <= xy[1] <= y1 - margin


def reachable_distance(ws: WorkspaceConfig, arm: int, start_xy: np.ndarray, direction: np.ndarray,
                       d_max: float, step: float = 0.005, table_margin: float = 0.0) -> float:
    """Largest d <= d_max with start + d*direction reachable by `arm` and on the table.

    Reach (a disk) and table (a box) are convex, so the feasible set along the
    ray is an interval [0, d*]; a simple forward scan finds d*.
    """
    start_xy = np.asarray(start_xy, dtype=float)[:2]
    if not arm_can_reach(ws, arm, start_xy):
        return -1.0
    best = 0.0
    n = int(np.ceil(d_max / step))
    for k in range(1, n + 1):
        dd = min(k * step, d_max)
        q = start_xy + dd * direction
        if not (arm_can_reach(ws, arm, q) and in_table(ws, q, table_margin)):
            break
        best = dd
    return best


def anchor_slack_distance(grasp_xy, anchor_xy, direction, arc, lift, p: PlannerParams, d_max: float) -> float:
    """Largest pull d so that the rope between anchor and pull gripper stays slack.

    Both grippers pinch the rope, so the gripper distance can never exceed the
    arc length between them; pulling to that point would only stretch the knot
    against the anchor. Allowed chord = anchor_slack_factor * arc - margin.
    """
    allowed = p.anchor_slack_factor * arc - p.anchor_slack_margin
    best = 0.0
    n = int(np.ceil(d_max / p.reach_step))
    for k in range(0, n + 1):
        dd = min(k * p.reach_step, d_max)
        q = grasp_xy + dd * direction
        chord = float(np.hypot(np.linalg.norm(q - anchor_xy), lift))
        if chord > allowed:
            break
        best = dd
    return best


def point_segment_distance(p, a, b) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def assign_arms(ws: WorkspaceConfig, grasp_xy, direction, desired: float, anchor_xy, p: PlannerParams):
    """Pick (pull_arm, anchor_arm_or_None, reachable_distance) or None.

    Prefers the assignment with the longer reachable pull; ties go to the pull
    arm whose base lies in the pull direction (the arms do not cross over).
    """
    options = []
    for pull_arm in (0, 1):
        other = 1 - pull_arm
        if anchor_xy is not None and not arm_can_reach(ws, other, anchor_xy):
            continue
        dist = reachable_distance(ws, pull_arm, grasp_xy, direction, desired, p.reach_step, p.table_margin)
        if dist < p.min_pull:
            continue
        base = np.asarray(ws.arm_bases[pull_arm], dtype=float)
        side = float(np.dot(unit(base - grasp_xy), direction))
        options.append((dist, side, pull_arm))
    if not options:
        return None
    options.sort(key=lambda o: (-round(o[0], 4), -o[1]))
    dist, _, pull_arm = options[0]
    return pull_arm, (1 - pull_arm) if anchor_xy is not None else None, dist


# ------------------------------------------------------- candidate kinds ----
def _anchor_options(d: Diagram, t: EndTuck, s_g: float, rope_d: float, p: PlannerParams):
    """(label, s_anchor) for anchors on the knot side: partner strand, then beyond previous pass."""
    out = []
    for off in p.anchor_offsets:
        for sgn in (+1, -1):
            s_a = t.s_partner + sgn * off
            out.append(("partner", s_a))
    if t.s_prev is not None:
        for off in p.anchor_offsets:
            out.append(("inner", t.s_prev - t.sigma * off))
    good = []
    g_xy = d.point_at(s_g)[:2]
    for lab, s_a in out:
        # stays on the knot side of the grasp (never in the tail being withdrawn)
        if t.sigma * (s_a - s_g) >= 0:
            continue
        if not grasp_clear(d, s_a, rope_d, p):
            continue
        if np.linalg.norm(d.point_at(s_a)[:2] - g_xy) < p.gripper_min_sep:
            continue
        good.append((lab, s_a))
    return good


def undo_tuck_candidates(d: Diagram, cfg: Config, p: PlannerParams) -> list[Candidate]:
    ws, ctrl, rope_d = cfg.workspace, cfg.control, cfg.rope.diameter
    lifts = [min(ctrl.lift_height, ws.max_lift)] + [min(l, ws.max_lift) for l in p.lift_variants]
    lifts = list(dict.fromkeys(round(l, 4) for l in lifts))
    centroid = knot_centroid(d)
    out: list[Candidate] = []
    for t in end_tucks(d):
        c_xy = d.crossings[t.crossing].point
        offsets = list(p.grasp_offsets)
        if t.s_prev is not None:  # also try the middle of the free arc before the last pass
            offsets.append(0.5 * abs(t.s_c - t.s_prev))
        offsets = [o for i, o in enumerate(offsets) if all(abs(o - q) > 0.005 for q in offsets[:i])]
        for g_off in offsets:
            s_g = t.s_c - t.sigma * g_off
            # stay between the last pass and the previous one
            if t.s_prev is not None and t.sigma * (s_g - t.s_prev) <= 0:
                continue
            if not grasp_clear(d, s_g, rope_d, p):
                continue
            g_xy = d.point_at(s_g)[:2]
            away = unit(g_xy - c_xy)
            rev_tan = unit(-t.sigma * d.tangent_at(s_g)[:2])  # along the rope, away from the crossing
            dirs = [(f"rot{int(a):+d}", rotate(rev_tan, a), abs(a)) for a in p.direction_offsets_deg]
            dirs.append(("chord", away, angle_deg(away, rev_tan)))
            out_c = unit(g_xy - centroid)
            if np.linalg.norm(out_c) > 0:
                dirs.append(("centroid", out_c, angle_deg(out_c, rev_tan)))
            desired = t.tail_length + p.pull_margin
            anchors = [("none", None)] + _anchor_options(d, t, s_g, rope_d, p)
            for dname, u, dev in dirs:
                if np.linalg.norm(u) == 0 or float(np.dot(u, away)) < p.min_away_cos:
                    continue
                for alab, s_a in anchors:
                    a_xy = d.point_at(s_a)[:2] if s_a is not None else None
                    for lift in lifts:
                        dist_goal = desired
                        if a_xy is not None:
                            arc = abs(s_g - s_a)
                            dist_goal = min(desired, anchor_slack_distance(g_xy, a_xy, u, arc, lift, p, desired))
                            if dist_goal < p.min_pull:
                                continue
                        asg = assign_arms(ws, g_xy, u, dist_goal, a_xy, p)
                        if asg is None:
                            continue
                        pull_arm, anchor_arm, dist = asg
                        if a_xy is not None and point_segment_distance(a_xy, g_xy, g_xy + dist * u) < p.gripper_min_sep:
                            continue
                        coverage = dist / desired
                        cost = (0.5 * t.tail_length / 0.10
                                + 0.4 * dev / 30.0
                                + (0.0 if a_xy is not None else 0.5)
                                + (0.1 if alab == "inner" else 0.0)
                                + 0.2 * abs(g_off - p.preferred_grasp_offset) / 0.015
                                + 0.6 * (1.0 - coverage)
                                + (0.15 if abs(lift - lifts[0]) > 1e-6 else 0.0))
                        move = Move(
                            pull=GraspSpec(xy=g_xy.copy(), s=float(s_g), arm=pull_arm),
                            direction=u.copy(), distance=float(dist), lift=float(lift),
                            anchor=(GraspSpec(xy=a_xy.copy(), s=float(s_a), arm=anchor_arm)
                                    if a_xy is not None else None),
                            speed=ctrl.pull_speed,
                            label=f"undo_tuck:end{t.end}:{dname}:anchor={alab}:off={g_off:.3f}",
                        )
                        out.append(Candidate(move=move, cost=float(cost), kind="undo_tuck", end=t.end,
                                             info=dict(s_c=t.s_c, crossing=t.crossing, tail=t.tail_length,
                                                       coverage=coverage, direction=dname, anchor=alab)))
    return out


def interior_arcs(d: Diagram) -> list[tuple[float, float]]:
    """Crossing-free arcs between consecutive passes inside the knot, longest first."""
    ss = [pp[0] for pp in d.passes()]
    arcs = [(ss[i], ss[i + 1]) for i in range(len(ss) - 1)]
    arcs.sort(key=lambda a: -(a[1] - a[0]))
    return arcs


def loosen_candidates(d: Diagram, cfg: Config, p: PlannerParams) -> list[Candidate]:
    ws, ctrl, rope_d = cfg.workspace, cfg.control, cfg.rope.diameter
    centroid = knot_centroid(d)
    out = []
    for rank, (s0, s1) in enumerate(interior_arcs(d)[: p.loosen_arcs]):
        mid = 0.5 * (s0 + s1)
        for s_g in (mid, mid - 0.25 * (s1 - s0), mid + 0.25 * (s1 - s0)):
            if not grasp_clear(d, s_g, rope_d, p):
                continue
            g_xy = d.point_at(s_g)[:2]
            u = unit(g_xy - centroid)
            if np.linalg.norm(u) == 0:
                continue
            for dist_goal in p.loosen_distances:
                asg = assign_arms(ws, g_xy, u, dist_goal, None, p)
                if asg is None:
                    continue
                pull_arm, _, dist = asg
                cost = 3.0 + 0.5 * rank + 0.2 * abs(s_g - mid) / max(s1 - s0, 1e-6) + 0.1 * (dist_goal != p.loosen_distances[0])
                move = Move(pull=GraspSpec(xy=g_xy.copy(), s=float(s_g), arm=pull_arm), direction=u.copy(),
                            distance=float(dist), lift=min(ctrl.lift_height, ws.max_lift), anchor=None,
                            speed=ctrl.pull_speed, label=f"loosen:arc{rank}")
                out.append(Candidate(move=move, cost=float(cost), kind="loosen", info=dict(arc=(s0, s1))))
                break  # one grasp point per arc and distance is enough
    return out


def spread_candidates(d: Diagram, cfg: Config, p: PlannerParams, base_cost: float) -> list[Candidate]:
    """Anchor near one end, pull near the other end straight away from it."""
    ws, ctrl, rope_d = cfg.workspace, cfg.control, cfg.rope.diameter
    L = d.length
    out = []
    for name, s_a, s_p in (("pullB", p.spread_end_offset, L - p.spread_end_offset),
                           ("pullA", L - p.spread_end_offset, p.spread_end_offset)):
        if not (grasp_clear(d, s_a, rope_d, p) and grasp_clear(d, s_p, rope_d, p)):
            continue
        a_xy, g_xy = d.point_at(s_a)[:2], d.point_at(s_p)[:2]
        u = unit(g_xy - a_xy)
        if np.linalg.norm(u) == 0:
            continue
        arc = abs(s_p - s_a)
        slack = anchor_slack_distance(g_xy, a_xy, u, arc, ctrl.lift_height, p, arc)
        if slack < p.min_pull:
            continue
        asg = assign_arms(ws, g_xy, u, slack, a_xy, p)
        if asg is None:
            continue
        pull_arm, anchor_arm, dist = asg
        move = Move(pull=GraspSpec(xy=g_xy.copy(), s=float(s_p), arm=pull_arm), direction=u.copy(),
                    distance=float(dist), lift=min(ctrl.lift_height, ws.max_lift),
                    anchor=GraspSpec(xy=a_xy.copy(), s=float(s_a), arm=anchor_arm),
                    speed=ctrl.pull_speed, label=f"spread:{name}")
        out.append(Candidate(move=move, cost=float(base_cost + 0.3 * (1 - dist / slack)), kind="spread",
                             info=dict(slack=slack)))
    return out
