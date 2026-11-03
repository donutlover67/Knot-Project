"""Clump-pulling method: camera summary, strand choice, the "doesn't budge" rule, episode loop."""

import numpy as np

from knotbot.config import Config
from knotbot.core.types import MoveResult, MoveStatus
from knotbot.perception.clump_view import ClumpView, clump_view
from knotbot.perception.image import CameraPerception
from knotbot.perception.synthetic import loop_curve, overhand_curve, render_rope_scene, straight_curve
from knotbot.planner.clump import ClumpPlanner


def _view(center=(0.05, 0.02)):
    """A clump around `center`: flat rope plus one raised strand on top."""
    rng = np.random.default_rng(0)
    xy = rng.normal(center, 0.02, size=(600, 2))
    h = np.full(600, 0.010)
    top = np.linalg.norm(xy - (np.asarray(center) + [0.01, 0.0]), axis=1) < 0.006
    h[top] = 0.021
    spots = [(np.asarray(center, float), 2e-4), (np.asarray(center) + [0.02, 0.0], 1e-4),
             (np.asarray(center) + [0.0, 0.02], 1e-4)]
    return ClumpView(points=np.c_[xy, h], crossing_spots=spots, ends=np.zeros((2, 2)))


def test_top_strand_first_and_pulled_outward():
    planner = ClumpPlanner(Config())
    moves = planner.propose(_view(), [])
    assert moves
    m = moves[0]
    assert m.pull.xy[0] > 0.05  # the raised strand sits at +x of the center
    center = planner.clump_center(_view())
    out = (m.pull.xy - center) / np.linalg.norm(m.pull.xy - center)
    assert float(out @ m.direction) > 0.99  # straight outward
    assert m.lift <= Config().workspace.max_lift and np.isclose(np.linalg.norm(m.direction), 1.0)


def _result(move, status, pulled):
    return MoveResult(move=move, status=status, distance_pulled=pulled, peak_tension=6.0)


def test_strand_that_doesnt_budge_is_replaced_by_a_different_strand():
    planner = ClumpPlanner(Config())
    first = planner.propose(_view(), [])[0]
    history = [_result(first, MoveStatus.FORCE_LIMIT, 0.005)]  # stopped by force after 5 mm
    for m in planner.propose(_view(), history):
        assert np.linalg.norm(m.pull.xy - first.pull.xy) >= planner.p.block_radius  # not the same strand


def test_slip_blocks_only_that_direction():
    planner = ClumpPlanner(Config())
    first = planner.propose(_view(), [])[0]
    second = planner.propose(_view(), [_result(first, MoveStatus.SLIP, 0.03)])[0]
    assert np.allclose(second.pull.xy, first.pull.xy)  # same strand ...
    assert float(second.direction @ first.direction) < np.cos(np.deg2rad(planner.p.block_angle_deg))  # ... new way


def test_grasp_pose_is_across_the_rope():
    from knotbot.perception.clump_view import grasp_pose

    xs = np.linspace(-0.05, 0.05, 200)
    pts = np.c_[xs, 0.3 * xs, np.full_like(xs, 0.010)]  # straight rope along direction (1, 0.3)
    v = ClumpView(points=pts, rope_radius=0.005)
    yaw, z = grasp_pose(v, np.array([0.0, 0.0]))
    along = np.array([1.0, 0.3]) / np.linalg.norm([1.0, 0.3])
    assert abs(np.cos(yaw) * along[0] + np.sin(yaw) * along[1]) < 1e-6  # jaws close across the rope
    assert np.isclose(z, 0.005)


def test_strand_that_moved_is_not_blocked():
    planner = ClumpPlanner(Config())
    first = planner.propose(_view(), [])[0]
    planner.propose(_view(), [_result(first, MoveStatus.FORCE_LIMIT, 0.05)])  # moved 5 cm, then stopped
    assert planner.blocks == []
    planner.propose(_view(), [_result(first, MoveStatus.FORCE_LIMIT, 0.05), _result(first, MoveStatus.SLIP, 0.0)])
    assert len(planner.blocks) == 1 and planner.blocks[0].direction is not None


def test_all_blocked_forgets_oldest_half():
    from knotbot.planner.clump import ClumpParams

    planner = ClumpPlanner(Config(), ClumpParams(turn_angles_deg=(0.0,)))
    moves = planner.propose(_view(), [])
    history = [_result(m, MoveStatus.FORCE_LIMIT, 0.0) for m in moves]
    assert planner.propose(_view(), history) == []  # every strand found stuck
    assert len(planner.blocks) == len(moves) - len(moves) // 2  # oldest half forgotten
    assert planner.propose(_view(), history)  # so some strands become available again


def test_moves_stay_on_table_and_in_reach():
    cfg = Config()
    planner = ClumpPlanner(cfg)
    (x0, x1), (y0, y1) = cfg.workspace.table_bounds
    for m in planner.propose(_view(center=(0.33, 0.24)), []):
        end = m.pull.xy + m.direction * m.distance
        assert x0 <= end[0] <= x1 and y0 <= end[1] <= y1
        base = np.asarray(cfg.workspace.arm_bases[m.pull.arm])
        assert np.linalg.norm(m.pull.xy - base) <= cfg.workspace.reach + 1e-9


def test_clump_view_counts_crossings_and_finds_ends():
    cfg = Config()
    perc = CameraPerception(cfg)
    straight = clump_view(perc, render_rope_scene(straight_curve(1), cfg, seed=1))
    assert straight.valid and straight.n_crossings == 0 and len(straight.ends) == 2
    loop = clump_view(perc, render_rope_scene(loop_curve(2), cfg, seed=2))
    assert loop.n_crossings == 1 and len(loop.ends) == 2
    knot = clump_view(perc, render_rope_scene(overhand_curve(4), cfg, seed=4))
    assert knot.n_crossings >= 3
    c = straight_curve(1)
    for e in straight.ends:  # each detected end is near a true rope end
        assert min(np.linalg.norm(e - c[0, :2]), np.linalg.norm(e - c[-1, :2])) < 0.02

