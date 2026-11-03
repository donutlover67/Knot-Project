"""Loosening move: push rope into a tight knot from both sides."""

import numpy as np

from knotbot.config import Config
from knotbot.control.feed import feed_move
from knotbot.hardware.mock import mock_rig
from knotbot.hardware.real import SafetyConfig

TWEEZERS = SafetyConfig(min_arm_separation=0.03)  # slim tweezer-like grippers
from knotbot.perception.clump_view import ClumpView
from knotbot.planner.clump import ClumpPlanner


def test_feed_pushes_both_grippers_toward_the_knot_and_releases():
    rig = mock_rig(safety=TWEEZERS)
    center = np.array([0.0, 0.0])
    grasps = np.array([[-0.03, 0.0], [0.03, 0.0]])
    res = feed_move(rig, grasps, center, rig.cfg.control, push=0.02)
    allowed = min(0.02, 0.5 * (0.06 - (TWEEZERS.min_arm_separation + 0.005)))  # stop before the tips meet
    assert res.status == "completed" and abs(res.pushed - allowed) < 0.004
    assert not rig.is_holding(0) and not rig.is_holding(1)
    assert all(g.events[-1] == "open" for g in rig.grippers)


def test_feed_stops_at_force_limit():
    holder = {}

    def force_of(arm):
        def f():
            rig = holder["rig"]
            if not (rig.is_holding(0) and rig.is_holding(1)):
                return np.zeros(3)
            gap = np.linalg.norm(rig.gripper_position(1)[:2] - rig.gripper_position(0)[:2])
            return np.array([max(0.0, 0.055 - gap) * 2000.0, 0, 0])  # knot solid after 5 mm of push
        return f

    rig = mock_rig(load_force=[force_of(0), force_of(1)], safety=TWEEZERS)
    holder["rig"] = rig
    res = feed_move(rig, np.array([[-0.03, 0.0], [0.03, 0.0]]), np.zeros(2), rig.cfg.control, push=0.02,
                    force_limit=5.0)
    assert res.status == "force_limit" and res.pushed < 0.01 and rig.healthy()


def test_feed_respects_gripper_size():
    rig = mock_rig()  # default: tool points must stay 6 cm apart
    res = feed_move(rig, np.array([[-0.03, 0.0], [0.03, 0.0]]), np.zeros(2), rig.cfg.control, push=0.02)
    assert res.status == "unsafe" and all(len(a.commands) == 0 for a in rig.arms)
    res = feed_move(rig, np.array([[-0.045, 0.0], [0.045, 0.0]]), np.zeros(2), rig.cfg.control, push=0.02)
    assert res.status == "completed" and res.pushed <= 0.5 * (0.09 - 0.065) + 0.002 and rig.healthy()


def test_feed_points_on_opposite_sides_and_tight_detection():
    cfg = Config()
    # A tight knot at the origin: one merged crossing spot, rope leaving to -x and +x.
    xs = np.r_[np.linspace(-0.2, -0.012, 150), np.linspace(0.012, 0.2, 150)]
    pts = np.c_[xs, 0.002 * np.sin(40 * xs), np.full_like(xs, 0.010)]
    blob = np.c_[np.random.default_rng(0).uniform(-0.012, 0.012, (200, 2)), np.full(200, 0.02)]
    view = ClumpView(points=np.r_[pts, blob], crossing_spots=[(np.zeros(2), 7e-4)], rope_radius=0.005)
    planner = ClumpPlanner(cfg)
    assert planner.knot_is_tight(view)
    grasps, yaws, center = planner.feed_points(view)
    assert np.linalg.norm(center) < 0.01
    assert grasps[0][0] < 0 < grasps[1][0]  # each arm takes the exit on its own side
    assert all(abs(np.linalg.norm(g - center) - planner.p.feed_r) < 0.008 for g in grasps)
