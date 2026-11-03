import numpy as np

from knotbot.config import Config
from knotbot.planner.recovery import recovery_move


def _blob():
    rng = np.random.default_rng(0)
    xy = rng.normal([0.05, 0.02], 0.02, size=(400, 2))
    h = np.full(400, 0.010)
    top = np.linalg.norm(xy - [0.06, 0.03], axis=1) < 0.008
    h[top] = 0.020  # a strand lying on top of another
    return np.c_[xy, h]


def test_recovery_grasps_top_strand_and_shifts_it():
    cfg = Config()
    m = recovery_move(_blob(), cfg)
    assert m is not None
    assert np.linalg.norm(m.pull.xy - [0.06, 0.03]) < 0.01
    assert np.isclose(np.linalg.norm(m.direction), 1.0)
    assert m.lift <= cfg.workspace.max_lift and m.anchor is None
    assert m.label.startswith("recover")


def test_recovery_tries_new_direction_each_attempt():
    cfg = Config()
    d0 = recovery_move(_blob(), cfg, attempt=0).direction
    d1 = recovery_move(_blob(), cfg, attempt=1).direction
    assert abs(float(np.dot(d0, d1))) < 0.2


def test_recovery_needs_points():
    assert recovery_move(None, Config()) is None
    assert recovery_move(np.zeros((3, 3)), Config()) is None
