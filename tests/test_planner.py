"""Tests for knotbot.planner (pure geometry, no simulator)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from knotbot.config import Config, arm_can_reach
from knotbot.core.types import Diagram, MoveResult, MoveStatus, Observation
from knotbot.planner.baseline import BaselinePlanner, move_kind
from knotbot.planner.candidates import angle_deg, end_tucks, is_knot_pattern, unit
from knotbot.topology.diagram import arc_length, planar_diagram

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------ synthetic knots ----
def overhand_centerline(scale=0.02, mirror=False, rotate_deg=0.0, offset=(0.0, 0.0), tail_split=0.5,
                        L=0.8, n_knot=600, n_tail=100, r=0.005, gap=0.35, blend=0.3) -> np.ndarray:
    """Open trefoil (x = sin t + 2 sin 2t, y = cos t - 2 cos 2t), cut at a lobe tip, straight tails.

    scale 0.02 gives a ~10 cm knot. z is raised on the over-strands (from
    -sin 3t), so `planar_diagram` finds 3 alternating crossings. `mirror`
    flips over/under (the other handedness). `tail_split` is the fraction of
    the spare length that goes to end A.
    """
    t = np.linspace(np.pi + gap, 3 * np.pi - gap, n_knot)
    P = np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t)], 1) * scale
    z = -np.sin(3 * t) * (-1 if mirror else 1)
    Lk = arc_length(np.c_[P, np.zeros(len(P))])[-1]
    spare = L - Lk
    tlA, tlB = spare * tail_split, spare * (1 - tail_split)

    def tail_dir(p, q):
        tan = unit(p - q)
        v = blend * tan + unit(p)
        return unit(v)

    dA, dB = tail_dir(P[0], P[3]), tail_dir(P[-1], P[-4])
    tA = np.array([P[0] + dA * s for s in np.linspace(tlA, 0, n_tail, endpoint=False)])
    tB = np.array([P[-1] + dB * s for s in np.linspace(0, tlB, n_tail + 1)[1:]])
    xy = np.r_[tA, P, tB]
    zz = np.r_[np.full(n_tail, z[0]), z, np.full(n_tail, z[-1])]
    zz = r + (zz - zz.min()) / (zz.max() - zz.min()) * 2 * r
    a = np.deg2rad(rotate_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = xy @ R.T + np.asarray(offset)
    return np.c_[xy, zz]


def make_obs(C, valid=True) -> Observation:
    return Observation(diagram=planar_diagram(C), source="oracle", valid=valid)


VARIANTS = [
    dict(),
    dict(mirror=True),
    dict(scale=0.016, rotate_deg=70, offset=(0.03, -0.02)),
    dict(mirror=True, scale=0.024, rotate_deg=-120, offset=(-0.04, 0.03)),
    dict(tail_split=0.35, rotate_deg=200),
]


@pytest.mark.parametrize("kw", VARIANTS)
def test_synthetic_overhand_is_a_knot_pattern(kw):
    d = planar_diagram(overhand_centerline(**kw))
    assert len(d.crossings) == 3
    assert is_knot_pattern(d)
    assert abs(d.length - 0.8) < 0.01


@pytest.mark.parametrize("kw", VARIANTS)
def test_undo_tuck_candidates_geometry(kw):
    cfg = Config()
    obs = make_obs(overhand_centerline(**kw))
    d = obs.diagram
    planner = BaselinePlanner(cfg)
    moves = planner.propose(obs, [])
    assert moves, "planner proposed nothing for a loose overhand"
    tucks = {t.end: t for t in end_tucks(d)}
    passes = [p[0] for p in d.passes()]
    ends_seen = set()
    for c in planner.candidates(obs):  # full list (propose truncates to max_candidates)
        m = c.move
        ws = cfg.workspace
        # reachable for the configured workspace
        assert arm_can_reach(ws, m.pull.arm, m.pull.xy)
        assert arm_can_reach(ws, m.pull.arm, m.pull.xy + m.distance * m.direction)
        assert m.lift <= ws.max_lift + 1e-9
        assert abs(np.linalg.norm(m.direction) - 1) < 1e-9
        if m.anchor is not None:
            assert m.anchor.arm != m.pull.arm
            assert arm_can_reach(ws, m.anchor.arm, m.anchor.xy)
        if c.kind != "undo_tuck":
            continue
        t = tucks[c.end]
        ends_seen.add(c.end)
        # grasp on the knot side of the last pass: on the free arc just inside it (seg0), or on the
        # next free arc further in (seg1)
        seg = int(m.label.rsplit("seg", 1)[1])
        lo, hi = (passes[-2 - seg], passes[-1 - seg]) if t.end == "B" else (passes[seg], passes[seg + 1])
        assert lo < m.pull.s < hi
        cross_idx = t.inward[seg][1]
        # direction points away from that crossing
        cxy = d.crossings[cross_idx].point
        assert np.dot(m.direction, unit(m.pull.xy - cxy)) > 0
        # pull is about the tail length (+margin), unless limited by reach/anchor slack
        pp = planner.params
        tail_eff = abs(t.s_end - t.inward[seg][0])
        assert m.distance <= max(1.0, pp.unanchored_factor) * tail_eff + pp.pull_margin + 1e-6
        assert m.distance >= 0.03
        # anchor (if any) is on the far half of the knot: beyond the partner pass, never in the tail
        if m.anchor is not None:
            assert (m.anchor.s - m.pull.s) * t.sigma < 0
            assert (m.anchor.s - t.s_partner) * t.sigma < 0
    assert ends_seen == {"A", "B"}
    # best candidate: an anchored undo-tuck roughly along the reversed tangent
    best = planner.last_candidates[0]
    assert best.kind == "undo_tuck"


def test_under_tail_end_ranked_first():
    """The end whose tail passes UNDER at its last crossing is preferred (sim: pulling it loosens,
    pulling the over-tail end tightened). In an alternating overhand exactly one end is like that."""
    for kw in VARIANTS:
        obs = make_obs(overhand_centerline(**kw))
        tucks = {t.end: t for t in end_tucks(obs.diagram)}
        assert tucks["A"].is_over != tucks["B"].is_over
        planner = BaselinePlanner(Config())
        planner.propose(obs, [])
        best = planner.last_candidates[0]
        assert best.kind == "undo_tuck" and not tucks[best.end].is_over
        assert best.move.label.endswith("seg0")


def _move_key(m):
    return (move_kind(m), *np.round(m.pull.xy, 3), *np.round(m.direction, 2), round(m.distance, 2),
            round(m.lift, 3), m.anchor is not None)


@pytest.mark.parametrize("kw", [dict(), dict(mirror=True, rotate_deg=40)])
def test_orientation_reversal_gives_equivalent_candidates(kw):
    C = overhand_centerline(**kw)
    p1, p2 = BaselinePlanner(Config()), BaselinePlanner(Config())
    m1 = p1.propose(make_obs(C), [])
    m2 = p2.propose(make_obs(C[::-1].copy()), [])
    best2 = m2[0]
    m1 = [c.move for c in p1.candidates(make_obs(C))]
    m2 = [c.move for c in p2.candidates(make_obs(C[::-1].copy()))]
    # Equivalent up to borderline threshold decisions (gripper separation, reach line search):
    # nearly every candidate of one orientation has a geometric twin in the other.
    def twin(m, others):
        return any(move_kind(m) == move_kind(o) and np.allclose(m.pull.xy, o.pull.xy, atol=2e-3)
                   and np.allclose(m.direction, o.direction, atol=2e-2) and abs(m.distance - o.distance) < 0.006
                   and (m.anchor is None) == (o.anchor is None)
                   and (m.anchor is None or np.allclose(m.anchor.xy, o.anchor.xy, atol=3e-3))
                   for o in others)
    assert abs(len(m1) - len(m2)) <= 0.15 * len(m1)
    assert np.mean([twin(m, m2) for m in m1]) > 0.8
    assert np.mean([twin(m, m1) for m in m2]) > 0.8
    # same ranking: best move geometrically equal up to a tie
    assert any(np.allclose(best2.pull.xy, m.pull.xy, atol=2e-3) and np.allclose(best2.direction, m.direction, atol=2e-2)
               for m in m1[:2])


def _matches(a, b, cfg_params):
    return (move_kind(a) == move_kind(b) and np.linalg.norm(a.pull.xy - b.pull.xy) <= cfg_params.block_radius
            and angle_deg(a.direction, b.direction) <= cfg_params.block_angle_deg)


@pytest.mark.parametrize("status", [MoveStatus.FORCE_LIMIT, MoveStatus.SLIP, MoveStatus.GRASP_FAILED,
                                    MoveStatus.UNREACHABLE])
def test_blocked_candidates_not_reproposed(status):
    cfg = Config()
    planner = BaselinePlanner(cfg)
    C = overhand_centerline()
    first = planner.propose(make_obs(C), [])[0]
    history = [MoveResult(move=first, status=status, distance_pulled=0.05, peak_tension=6.0)]
    # the rope moved a little since: blocks must match geometrically
    C2 = C.copy()
    C2[:, :2] += np.array([0.004, -0.003])
    moves = planner.propose(make_obs(C2), history)
    assert moves
    assert not any(_matches(m, first, planner.params) for m in moves)
    assert not _matches(moves[0], first, planner.params)
    # a second failure blocks another one; the first stays blocked
    second = moves[0]
    history.append(MoveResult(move=second, status=status))
    moves = planner.propose(make_obs(C2), history)
    assert not any(_matches(m, first, planner.params) or _matches(m, second, planner.params) for m in moves)


def test_completed_without_progress_is_blocked_but_progress_is_not():
    cfg = Config()
    C = overhand_centerline()
    planner = BaselinePlanner(cfg)
    first = planner.propose(make_obs(C), [])[0]
    hist = [MoveResult(move=first, status=MoveStatus.COMPLETED, distance_pulled=first.distance)]
    moves = planner.propose(make_obs(C), hist)  # nothing changed
    assert not any(_matches(m, first, planner.params) for m in moves)

    planner = BaselinePlanner(cfg)
    first = planner.propose(make_obs(C), [])[0]
    hist = [MoveResult(move=first, status=MoveStatus.COMPLETED, distance_pulled=first.distance)]
    C_short = overhand_centerline(L=0.74, tail_split=0.5)  # both tails got 3 cm shorter: progress
    moves = planner.propose(make_obs(C_short), hist)
    assert any(_matches(m, first, planner.params) for m in moves)


def test_blocks_expire_and_reset_on_new_episode():
    cfg = Config()
    planner = BaselinePlanner(cfg)
    C = overhand_centerline()
    first = planner.propose(make_obs(C), [])[0]
    planner.propose(make_obs(C), [MoveResult(move=first, status=MoveStatus.FORCE_LIMIT)])
    assert planner.blocks
    # new episode: shorter history resets the bookkeeping
    moves = planner.propose(make_obs(C), [])
    assert not planner.blocks
    assert _matches(moves[0], first, planner.params)


def test_invalid_or_unknotted_observations():
    planner = BaselinePlanner(Config())
    assert planner.propose(make_obs(overhand_centerline(), valid=False), []) == []
    straight = np.c_[np.linspace(-0.35, 0.35, 100), np.zeros(100), np.full(100, 0.005)]
    assert planner.propose(make_obs(straight), []) == []


def test_non_knot_pattern_gets_spread_move_first():
    # A single curl: one crossing (not an overhand pattern).
    t = np.linspace(0, 2 * np.pi * 0.9, 300)
    loop = np.c_[0.04 * np.sin(t), 0.04 * (1 - np.cos(t))]
    tailA = np.c_[np.linspace(-0.3, 0, 60, endpoint=False), np.zeros(60)]
    end = loop[-1]
    dirB = unit(loop[-1] - loop[-2])
    tailB = np.array([end + dirB * s for s in np.linspace(0.005, 0.3, 60)])
    xy = np.r_[tailA, loop, tailB]
    z = np.full(len(xy), 0.005)
    z[60 + 150:] += 0.006  # second half above the first half
    d = planar_diagram(np.c_[xy, z])
    assert 1 <= len(d.crossings) <= 2
    planner = BaselinePlanner(Config())
    moves = planner.propose(Observation(d, "oracle"), [])
    assert moves and move_kind(moves[0]) == "spread"
    m = moves[0]
    assert m.anchor is not None and m.anchor.arm != m.pull.arm


def test_planner_and_controller_do_not_import_simulator():
    code = (
        "import sys\n"
        "import knotbot.control, knotbot.control.pull_controller, knotbot.control.episode\n"
        "import knotbot.planner, knotbot.planner.baseline, knotbot.planner.candidates\n"
        "bad = [m for m in sys.modules if m == 'mujoco' or m.startswith('mujoco.')\n"
        "       or m.startswith('knotbot.sim') or m == 'knotbot.hardware.sim_arms']\n"
        "assert not bad, bad\n"
        "print('ok')\n"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout


def test_loosen_boost_is_optional():
    C = overhand_centerline()
    planner = BaselinePlanner(Config())
    planner.loosen_after_failures = 2
    hist = []
    for _ in range(2):
        m = planner.propose(make_obs(C), hist)[0]
        assert move_kind(m) == "undo_tuck"
        hist.append(MoveResult(move=m, status=MoveStatus.FORCE_LIMIT))
    m = planner.propose(make_obs(C), hist)[0]
    assert move_kind(m) == "loosen"
    d = planar_diagram(C)
    centroid = np.mean([c.point for c in d.crossings], axis=0)
    assert np.dot(m.direction, unit(m.pull.xy - centroid)) > 0.99
    assert m.anchor is None and 0.03 <= m.distance <= 0.05 + 1e-9
    # default: no boost
    planner = BaselinePlanner(Config())
    hist = []
    for _ in range(3):
        m = planner.propose(make_obs(C), hist)[0]
        assert move_kind(m) == "undo_tuck"
        hist.append(MoveResult(move=m, status=MoveStatus.FORCE_LIMIT))


def test_never_gives_up_while_crossings_remain():
    """When every candidate has been blocked, the least-blocked ones are proposed again."""
    planner = BaselinePlanner(Config())
    planner.params.block_ttl = 1000
    C = overhand_centerline()
    hist = []
    for _ in range(60):
        moves = planner.propose(make_obs(C), hist)
        assert moves
        hist.append(MoveResult(move=moves[0], status=MoveStatus.FORCE_LIMIT))


def test_recenter_first_when_knot_near_table_edge():
    cfg = Config()
    C = overhand_centerline(offset=(-0.30, -0.22), rotate_deg=30)
    planner = BaselinePlanner(cfg)
    m = planner.propose(make_obs(C), [])[0]
    assert move_kind(m) == "recenter"
    d = planar_diagram(C)
    centroid = np.mean([c.point for c in d.crossings], axis=0)
    assert np.dot(m.direction, unit(-centroid)) > 0.99
    assert m.anchor is None and m.distance >= 0.03
    # not more than twice in a row
    hist = [MoveResult(move=m, status=MoveStatus.COMPLETED)] * 2
    planner2 = BaselinePlanner(cfg)
    planner2._seen = 2  # pretend these were ingested (no progress blocking)
    assert move_kind(planner2.propose(make_obs(C), hist)[0]) != "recenter"
    # centered knot: tuck moves first
    assert move_kind(BaselinePlanner(cfg).propose(make_obs(overhand_centerline()), [])[0]) == "undo_tuck"
