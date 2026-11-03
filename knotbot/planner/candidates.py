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
undo_tuck  grasp the rope a few cm on the knot side of the last pass (on the
           free arc just inside it, "seg0", or on the next free arc further
           in, "seg1", when the last two passes are too close for a gripper),
           and pull that point (lifted 3 cm) away from the crossing, along
           the reversed rope tangent, by ~1.3 x the tail length + 6 cm, so the
           free end is drawn back through the loop. Ranking prefers the end
           whose tail passes UNDER its last crossing: in simulation, pulling
           that end loosened the knot in every trial, pulling the over-tail end
           tightened it. Unanchored pulls are preferred; anchored variants
           (second arm on the far half of the knot, beyond the partner pass)
           are alternatives (in sim they caused contact faults and did not
           help more). The pull is partial in general; the episode repeats it.
recenter   drag the knot body (top strand near the centroid, lifted 1 cm)
           toward the table center; first while the knot is near the table
           edge (pulls there get truncated), at most twice in a row.
loosen     grasp the longest crossing-free arc inside the knot and pull it a
           few cm outward from the knot centroid (fallback only).
spread     anchor near one end, pull near the other end away from it, to
           straighten a rope whose crossings do not form a knot pattern
           (first choice with 1-2 crossings).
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
    grasp_segments: int = 2  # free arcs (counted from the end) that may hold the pull grasp
    grasp_pass_margin: float = 0.01  # m, grasp at least this far from the next pass inward
    inner_segment_penalty: float = 0.5
    direction_offsets_deg: tuple = (0.0, 30.0, -30.0, 60.0, -60.0)  # around the reversed tangent
    min_away_cos: float = 0.2  # direction must point away from the crossing: cos(angle) >= this
    pull_margin: float = 0.06  # m pulled beyond the tail length
    unanchored_factor: float = 1.3  # unanchored pulls: factor * tail + margin (the knot drags along)
    over_tail_penalty: float = 2.0  # cost for an end whose tail is the OVER strand at its last crossing
    unanchored_penalty: float = 0.0  # sim: unanchored pulls loosen as well and never cause faults
    anchored_penalty: float = 0.3
    min_pull: float = 0.03  # m, shorter candidate pulls are dropped
    crossing_clearance_diam: float = 1.5  # grasp >= this many rope diameters from any crossing
    strand_clearance_diam: float = 1.2  # grasp >= this many diameters from any other strand
    strand_window: float = 0.03  # m of own rope (each side) ignored by the strand clearance test
    allow_top_strand: bool = True  # accept grasps next to lower strands (gripper takes the top one)
    top_margin_diam: float = 0.5  # ... if this strand is higher than all near strands by this
    anchor_step: float = 0.015  # m, sampling of far-anchor positions
    anchor_body_margin: float = 0.02  # m, anchors may sit this far outside the first/last pass
    anchor_beyond_partner: float = 0.02  # m, anchors at least this far past the partner pass
    max_anchors: int = 3
    anchor_slack_factor: float = 0.85  # rope between grippers may straighten to this fraction of its arc
    anchor_slack_margin: float = 0.01  # m
    gripper_min_sep: float = 0.035  # m, min xy distance between the two grippers (and pull path to anchor)
    lift_variants: tuple = (0.015, 0.05)  # extra lifts besides control.lift_height
    loosen_distances: tuple = (0.03, 0.05)
    loosen_base_cost: float = 5.0  # fallback only (sim: rarely helped)
    loosen_arcs: int = 2  # how many longest interior arcs to try
    spread_end_offset: float = 0.03  # m from the rope end for spread grasps
    reach_step: float = 0.005  # m, line-search resolution for reachable pull distance
    table_margin: float = 0.0  # m, pulled point stays this far inside workspace.table_bounds
    max_candidates: int = 80
    # keep the knot away from the table edge
    safe_margin: float = 0.10  # m, "safe box" = table_bounds shrunk by this
    edge_penalty: float = 0.5  # cost per 10 cm the pull end point lies outside the safe box
    recenter_cost: float = 0.0  # cost of a recenter move while the knot is outside the safe box
    recenter_cost_idle: float = 9.0  # ... and while it is inside (last resort)
    recenter_fraction: float = 0.8  # drag the knot this fraction of the way to the table center
    recenter_lift: float = 0.01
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
    inward: tuple = ()  # (s, crossing_index) of all passes, from the end inward (inward[0] = last pass)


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
        inward = tuple((q[0], q[1]) for q in (passes if end == "A" else passes[::-1]))
        out.append(EndTuck(end=end, sigma=sigma, s_end=s_end, s_c=s_c, crossing=ci, is_over=is_over,
                           s_prev=s_prev, s_partner=s_partner, tail_length=abs(s_end - s_c), inward=inward))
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
    """(label, s_anchor) anchors on the far half of the knot.

    The anchor lies on the knot side of the grasp and BEYOND the partner pass
    of the last crossing (seen from the grasp), i.e. on the other half of the
    knot. Simulation showed anchors between the grasp and the partner pass (on
    the loop the other strand runs through) just cinch that loop and stop at the
    force limit after a few cm, while far anchors pin the knot body so the tail
    is drawn through instead of the whole knot sliding across the table. The
    arc between grasp and a far anchor is long, so the anchor does not limit
    the pull.
    """
    passes = [q[0] for q in d.passes()]
    body_lo, body_hi = passes[0] - p.anchor_body_margin, passes[-1] + p.anchor_body_margin
    g_xy = d.point_at(s_g)[:2]
    cands = []
    # Grid anchored at the partner pass, so it does not depend on the centerline orientation.
    k = 0
    while True:
        s_a = t.s_partner - t.sigma * (p.anchor_beyond_partner + k * p.anchor_step)
        k += 1
        if not (body_lo <= s_a <= body_hi):
            break
        if not grasp_clear(d, s_a, rope_d, p):
            continue
        a_xy = d.point_at(s_a)[:2]
        if np.linalg.norm(a_xy - g_xy) < p.gripper_min_sep:
            continue
        cands.append((abs(s_a - t.s_partner), float(s_a)))
    cands.sort()
    out, used = [], []
    for _, s_a in cands:  # just past the partner pass first, spread >= 3 cm apart
        if all(abs(s_a - u) >= 0.03 for u in used):
            used.append(s_a)
            out.append(("far", s_a))
        if len(out) >= p.max_anchors:
            break
    return out


def undo_tuck_candidates(d: Diagram, cfg: Config, p: PlannerParams) -> list[Candidate]:
    ws, ctrl, rope_d = cfg.workspace, cfg.control, cfg.rope.diameter
    lifts = [min(ctrl.lift_height, ws.max_lift)] + [min(l, ws.max_lift) for l in p.lift_variants]
    lifts = list(dict.fromkeys(round(l, 4) for l in lifts))
    centroid = knot_centroid(d)
    out: list[Candidate] = []
    for t in end_tucks(d):
        # Grasp positions: on the free arc just inside the last pass (segment 0) and,
        # e.g. when the last two passes are too close together for a gripper, on the
        # next free arc further in (segment 1, drawing the tail back through two passes).
        grasps = []
        for seg in range(min(p.grasp_segments, len(t.inward))):
            s_near, ci_near = t.inward[seg]
            s_far = t.inward[seg + 1][0] if seg + 1 < len(t.inward) else None
            offsets = list(p.grasp_offsets)
            if s_far is not None:
                offsets.append(0.5 * abs(s_near - s_far))
            offsets = [o for i, o in enumerate(offsets) if all(abs(o - q) > 0.005 for q in offsets[:i])]
            for g_off in offsets:
                s_g = s_near - t.sigma * g_off
                if s_far is not None and t.sigma * (s_g - s_far) <= p.grasp_pass_margin:
                    continue  # stay between the two passes
                grasps.append((seg, g_off, s_g, ci_near, abs(t.s_end - s_near)))
        for seg, g_off, s_g, ci_near, tail_eff in grasps:
            c_xy = d.crossings[ci_near].point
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
            anchors = [("none", None)] + (_anchor_options(d, t, s_g, rope_d, p) if seg == 0 else [])
            for dname, u, dev in dirs:
                if np.linalg.norm(u) == 0 or float(np.dot(u, away)) < p.min_away_cos:
                    continue
                for alab, s_a in anchors:
                    a_xy = d.point_at(s_a)[:2] if s_a is not None else None
                    # Without an anchor part of the pull only drags the knot, so pull further.
                    desired = (tail_eff + p.pull_margin if a_xy is not None
                               else p.unanchored_factor * tail_eff + p.pull_margin)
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
                        cost = (p.over_tail_penalty * float(t.is_over)
                                + p.inner_segment_penalty * seg
                                + 0.2 * t.tail_length / 0.10
                                + 0.4 * dev / 30.0
                                + (p.anchored_penalty if a_xy is not None else p.unanchored_penalty)
                                + 0.2 * abs(g_off - p.preferred_grasp_offset) / 0.015
                                + 0.6 * (1.0 - coverage)
                                + (0.15 if abs(lift - lifts[0]) > 1e-6 else 0.0)
                                + p.edge_penalty * outside_safe_box(ws, g_xy + dist * u, p) / 0.10)
                        move = Move(
                            pull=GraspSpec(xy=g_xy.copy(), s=float(s_g), arm=pull_arm),
                            direction=u.copy(), distance=float(dist), lift=float(lift),
                            anchor=(GraspSpec(xy=a_xy.copy(), s=float(s_a), arm=anchor_arm)
                                    if a_xy is not None else None),
                            speed=ctrl.pull_speed,
                            label=f"undo_tuck:end{t.end}:{dname}:anchor={alab}:off={g_off:.3f}:seg{seg}",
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
                cost = p.loosen_base_cost + 0.5 * rank + 0.2 * abs(s_g - mid) / max(s1 - s0, 1e-6) + 0.1 * (dist_goal != p.loosen_distances[0])
                move = Move(pull=GraspSpec(xy=g_xy.copy(), s=float(s_g), arm=pull_arm), direction=u.copy(),
                            distance=float(dist), lift=min(ctrl.lift_height, ws.max_lift), anchor=None,
                            speed=ctrl.pull_speed, label=f"loosen:arc{rank}")
                out.append(Candidate(move=move, cost=float(cost), kind="loosen", info=dict(arc=(s0, s1))))
                break  # one grasp point per arc and distance is enough
    return out


def outside_safe_box(ws: WorkspaceConfig, xy: np.ndarray, p: PlannerParams) -> float:
    """How far (m) xy lies outside the table bounds shrunk by p.safe_margin (0 inside)."""
    (x0, x1), (y0, y1) = ws.table_bounds
    m = p.safe_margin
    dx = max(x0 + m - xy[0], 0.0, xy[0] - (x1 - m))
    dy = max(y0 + m - xy[1], 0.0, xy[1] - (y1 - m))
    return float(np.hypot(dx, dy))


def recenter_candidates(d: Diagram, cfg: Config, p: PlannerParams) -> list[Candidate]:
    """Drag the knot back toward the table center when it sits near the table edge.

    Unanchored tuck pulls drag the whole knot a little each time; near the edge
    the next pulls get truncated by the table bounds (or reach) and stop making
    progress. This move grasps the knot body on a top strand close to the knot
    centroid and pulls it (lifted 1 cm) toward the middle of the table. It is
    ranked first only while the knot centroid is outside the safe box; otherwise
    it is a last resort.
    """
    ws, ctrl, rope_d = cfg.workspace, cfg.control, cfg.rope.diameter
    if not d.crossings:
        return []
    centroid = knot_centroid(d)
    off = outside_safe_box(ws, centroid, p)
    (x0, x1), (y0, y1) = ws.table_bounds
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    goal_d = float(np.linalg.norm(center - centroid))
    if goal_d < 0.03:
        return []
    u = unit(center - centroid)
    passes = [q[0] for q in d.passes()]
    pts = []
    for s_g in np.arange(passes[0], passes[-1], 0.01):
        if grasp_clear(d, s_g, rope_d, p):
            xy = d.point_at(s_g)[:2]
            pts.append((float(np.linalg.norm(xy - centroid)), float(s_g), xy))
    pts.sort(key=lambda x: x[0])
    out = []
    for _, s_g, g_xy in pts[:3]:
        dist_goal = float(np.clip(p.recenter_fraction * goal_d, p.min_pull, 0.25))
        asg = assign_arms(ws, g_xy, u, dist_goal, None, p)
        if asg is None:
            continue
        pull_arm, _, dist = asg
        cost = (p.recenter_cost if off > 0 else p.recenter_cost_idle) + 0.05 * len(out)
        move = Move(pull=GraspSpec(xy=g_xy.copy(), s=s_g, arm=pull_arm), direction=u.copy(), distance=float(dist),
                    lift=min(p.recenter_lift, ws.max_lift), anchor=None, speed=ctrl.pull_speed, label="recenter")
        out.append(Candidate(move=move, cost=float(cost), kind="recenter", info=dict(off=off)))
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
