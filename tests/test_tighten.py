"""Tight knots for the trials: tied, pulled tight on the tails, released, laid on the table."""

import numpy as np

from knotbot.config import Config
from knotbot.knots.tighten import tight_overhand
from knotbot.sim.pbd_simulator import PBDRopeSim
from knotbot.topology.check import knot_report


def test_tight_knot_is_knotted_compact_and_on_the_table():
    cfg = Config()
    k = tight_overhand(600, cfg, force=10.0)
    c = k.centerline
    rep = knot_report(c)
    assert rep.knotted and rep.knot_type == "trefoil"
    assert k.tighten_force >= 10.0
    assert rep.knot_core_length < 0.2  # a loose generated knot uses 0.3-0.45 m
    (x0, x1), (y0, y1) = cfg.workspace.table_bounds
    assert x0 <= c[:, 0].min() and c[:, 0].max() <= x1 and y0 <= c[:, 1].min() and c[:, 1].max() <= y1
    assert abs(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() - cfg.rope.length) < 0.01


def test_tight_knot_stays_tight_on_its_own_and_is_deterministic():
    cfg = Config()
    a = tight_overhand(602, cfg)
    b = tight_overhand(602, cfg)
    assert np.allclose(a.centerline, b.centerline)
    sim = PBDRopeSim(cfg, a.centerline)
    sim.settle(3.0)  # a released tight cotton knot does not loosen or untie by itself
    rep = knot_report(sim.rope_centerline())
    assert rep.knotted and rep.knot_core_length < 0.2
