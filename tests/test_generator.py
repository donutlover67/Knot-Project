"""Tests for knotbot.knots.generator (loose overhand starting shapes)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from knotbot.config import RopeConfig, WorkspaceConfig
from knotbot.knots import KnotParams, generate_overhand, generate_unknotted_loop
from knotbot.topology.diagram import arc_length, planar_diagram

WS = WorkspaceConfig()
MARGIN = 0.02


def _min_nonadjacent(c: np.ndarray, d: float) -> float:
    s = arc_length(c)
    D = cdist(c, c)
    far = np.abs(s[:, None] - s[None, :]) > 2 * d
    return float(D[far].min())


def _check_shape(g, rope: RopeConfig, ws: WorkspaceConfig = WS):
    c = g.centerline
    assert c.shape[1] == 3 and 350 <= len(c) <= 450
    assert abs(arc_length(c)[-1] - rope.length) <= 0.005 * rope.length
    assert c[:, 2].min() >= rope.radius - 1e-6
    (xlo, xhi), (ylo, yhi) = ws.table_bounds
    assert c[:, 0].min() >= xlo + MARGIN and c[:, 0].max() <= xhi - MARGIN
    assert c[:, 1].min() >= ylo + MARGIN and c[:, 1].max() <= yhi - MARGIN
    assert _min_nonadjacent(c, rope.diameter) >= 1.05 * rope.diameter
    assert min(g.tail_lengths) >= 0.08
    D = planar_diagram(c)
    assert len(D.crossings) == g.expected_crossings
    passes = [over for _, _, over in D.passes()]
    assert tuple(passes) == g.pass_pattern
    for cr in D.crossings:  # over strand clearly above the under strand
        assert cr.height_gap >= 1.05 * rope.diameter
    return D


@pytest.fixture(scope="module")
def knots_08():
    rope = RopeConfig()
    return rope, [generate_overhand(seed, rope, WS) for seed in range(200)]


def test_overhand_200_seeds(knots_08):
    rope, knots = knots_08
    for g in knots:
        D = _check_shape(g, rope)
        assert g.expected_crossings == 3 and g.is_knot
        passes = [over for _, _, over in D.passes()]
        assert len(passes) == 6
        assert all(passes[i] != passes[i + 1] for i in range(5)), f"seed {g.seed} not alternating"
        signs = {cr.sign for cr in D.crossings}
        assert signs == {1 if g.handedness == "right" else -1}, f"seed {g.seed}"


def test_overhand_variety(knots_08):
    _, knots = knots_08
    hands = [g.handedness for g in knots]
    assert 60 <= hands.count("right") <= 140
    loops = np.array([g.loop_size for g in knots])
    assert loops.max() - loops.min() > 0.025
    bodies = np.array([g.body_length for g in knots])
    assert 0.24 <= bodies.min() and bodies.max() <= 0.50
    tails = np.array([g.tail_lengths for g in knots])
    assert np.abs(tails[:, 0] - tails[:, 1]).max() > 0.1  # uneven tails occur
    centers = np.array([g.center for g in knots])
    assert centers.std(axis=0).min() > 0.05
    assert np.mean([g.opening for g in knots]) > 0.03  # loose: a big face in every knot on average
    assert np.mean([g.tails_reachable for g in knots]) > 0.95


@pytest.mark.parametrize("length", [0.6, 1.0])
def test_other_rope_lengths(length):
    rope = RopeConfig(length=length)
    for seed in range(25):
        g = generate_overhand(seed, rope, WS)
        _check_shape(g, rope)
        passes = [over for _, _, over in planar_diagram(g.centerline).passes()]
        assert all(passes[i] != passes[i + 1] for i in range(5))


def test_deterministic():
    rope = RopeConfig()
    a, b = generate_overhand(7, rope, WS), generate_overhand(7, rope, WS)
    assert np.array_equal(a.centerline, b.centerline)
    assert a.params == b.params
    c = generate_overhand(8, rope, WS)
    assert not np.allclose(a.centerline[:, :2], c.centerline[:, :2])
    u1, u2 = generate_unknotted_loop(3, rope, WS), generate_unknotted_loop(3, rope, WS)
    assert np.array_equal(u1.centerline, u2.centerline)


def test_fixed_params():
    rope = RopeConfig()
    p = KnotParams(handedness="left", loop_size=0.09, rotation=0.3, center=(0.0, 0.0))
    for seed in range(5):
        g = generate_overhand(seed, rope, WS, p)
        _check_shape(g, rope)
        assert g.handedness == "left" and g.loop_size == 0.09
        assert g.params.rotation == 0.3 and g.center == (0.0, 0.0)
        body = g.centerline[(g.arc_length > g.tail_lengths[0]) & (g.arc_length < rope.length - g.tail_lengths[1])]
        assert np.linalg.norm(body[:, :2].mean(axis=0)) < 0.01


@pytest.mark.parametrize("kind", ["loop", "fake_overhand"])
def test_unknotted_loop_shape(kind):
    rope = RopeConfig()
    for seed in range(15):
        g = generate_unknotted_loop(seed, rope, WS, kind=kind)
        assert g.kind == kind and not g.is_knot
        D = _check_shape(g, rope)
        assert len(D.crossings) == (1 if kind == "loop" else 3)
        if kind == "fake_overhand":
            passes = [over for _, _, over in D.passes()]
            assert any(passes[i] == passes[i + 1] for i in range(5))  # not alternating


def test_unknotted_kind_from_seed():
    kinds = {generate_unknotted_loop(seed).kind for seed in range(12)}
    assert kinds == {"loop", "fake_overhand"}


def test_knot_check_agrees():
    check = pytest.importorskip("knotbot.topology.check")
    for seed in range(10):
        assert check.is_knotted(generate_overhand(seed).centerline)
        assert not check.is_knotted(generate_unknotted_loop(seed).centerline)


def test_plot_knot(tmp_path):
    pytest.importorskip("matplotlib")
    from knotbot.knots import plot_knot

    out = tmp_path / "k.png"
    plot_knot(generate_overhand(0), out)
    assert out.stat().st_size > 1000
