import numpy as np
import pytest

from knotbot.config import Config
from knotbot.sim.rope_model import ROPE_MARGIN, prepare_centerline
from knotbot.sim.shapes import crossing_loop, straight
from knotbot.sim.simulator import RopeSim


def test_prepare_centerline_resamples_and_rescales():
    cfg = Config()
    # Wiggly input, 3% too long, many points.
    s = np.linspace(0, 1, 500)
    P = np.c_[0.6 * s - 0.3, 0.05 * np.sin(8 * s), np.full_like(s, cfg.rope.radius)]
    L = np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))
    P *= 1.03 * cfg.rope.length / L
    P[:, 2] = cfg.rope.radius
    V = prepare_centerline(cfg, P)
    assert V.shape == (cfg.rope.n_segments + 1, 3)
    seg = np.linalg.norm(np.diff(V, axis=0), axis=1)
    assert np.allclose(seg, cfg.rope.segment_length, rtol=1e-9)
    assert V[:, 2].min() >= cfg.rope.radius - 1e-12


def test_prepare_centerline_rejects_wrong_length():
    cfg = Config()
    P = straight(cfg)
    P[:, :2] *= 1.1
    with pytest.raises(ValueError):
        prepare_centerline(cfg, P)


def test_mass_and_friction_honored():
    cfg = Config()
    P, _ = crossing_loop(cfg)
    sim = RopeSim(cfg, P)
    m = sim.model
    assert np.isclose(m.body_mass[sim.rope_body_ids].sum(), cfg.rope.mass, rtol=1e-6)
    sim.settle(0.3)
    d = sim.data
    rope = set(sim.rope_geom_ids.tolist())
    seen = {"table": False, "rope": False}
    for c in (d.contact[i] for i in range(d.ncon)):
        g1, g2 = int(c.geom1), int(c.geom2)
        if sim.table_geom_id in (g1, g2):
            assert np.isclose(c.friction[0], cfg.rope.friction_table)
            seen["table"] = True
        elif g1 in rope and g2 in rope:
            assert np.isclose(c.friction[0], cfg.rope.friction_rope)
            seen["rope"] = True
    assert all(seen.values()), seen
    # Rope rests on the table (center at radius + contact margin).
    z = sim.rope_centerline()[:, 2]
    assert np.median(z) == pytest.approx(cfg.rope.radius + ROPE_MARGIN, abs=3e-4)
    assert sim.is_stable()
