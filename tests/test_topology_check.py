"""Tests for knotbot.topology.invariants / check (knot detection + knot core)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from knotbot.topology.check import (
    KnotReport,
    crossing_sequence,
    is_knotted,
    knot_core,
    knot_report,
)
from knotbot.topology.diagram import planar_diagram
from knotbot.topology.invariants import (
    GaussCode,
    _poly_det,
    _poly_det_exact,
    alexander_matrix,
    alexander_polynomial,
    closed_gauss_code,
    closure_polyline,
    knot_determinant,
    reduce_gauss,
)


# ------------------------------------------------------------- helpers ----
def resample(P: np.ndarray, n: int) -> np.ndarray:
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, P[:, k]) for k in range(3)], 1)


def open_knot(kind: str = "trefoil", scale: float = 0.02, zscale: float = 0.01,
              tail: float = 0.3, cut: float = 0.5, n: int = 200) -> np.ndarray:
    """Closed parametric knot cut open at its outermost point, with long
    straight radial tails lying on the table (z = 0)."""
    if kind == "trefoil":
        t = np.linspace(np.pi / 3 + cut, np.pi / 3 + 2 * np.pi - cut, 400)
        P = np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], 1)
    elif kind == "figure-eight":
        t = np.linspace(cut, 2 * np.pi - cut, 400)
        P = np.stack([(2 + np.cos(2 * t)) * np.cos(3 * t), (2 + np.cos(2 * t)) * np.sin(3 * t),
                      np.sin(4 * t)], 1)
    else:
        raise ValueError(kind)
    P = P * np.array([scale, scale, zscale])

    def tail_end(e):
        d = e[:2] / np.linalg.norm(e[:2])
        return np.array([e[0] + d[0] * tail, e[1] + d[1] * tail, 0.0])

    return resample(np.vstack([tail_end(P[0]), P, tail_end(P[-1])]), n)


def straight(n=100):
    x = np.linspace(-0.4, 0.4, n)
    return np.stack([x, 0.01 * x, np.full(n, 0.005)], 1)


def kink(n=150):
    """Prolate cycloid: one R1 loop (exactly one crossing)."""
    t = np.linspace(-3.0, 3.0, n)
    return np.stack([0.03 * (t - 2 * np.sin(t)), -0.03 * np.cos(t), 0.005 + 0.002 * np.sin(t)], 1)


def coil(over: bool = True, n=200):
    """Rope coiled twice (spiral, rising), the inner tail then runs straight out
    across both turns, over (or under) them. Two crossings, unknotted."""
    t = np.linspace(0, 4 * np.pi, 300)
    r = 0.04 + 0.006 * t
    P = np.stack([r * np.cos(t), r * np.sin(t), 0.005 + 0.002 * t], 1)
    zt = 0.06 if over else -0.02
    tail_in = np.array([[0.04, -0.01, zt], [0.04, -0.4, zt]])[::-1]  # leaves inner start downward
    tail_in = np.vstack([tail_in, [[0.04, -0.005, zt]]])
    tail_out = np.array([[P[-1, 0] + 0.3, P[-1, 1], 0.005]])
    return resample(np.vstack([tail_in, P, tail_out]), n)


def rigid(P, angle=0.7, shift=(0.1, -0.2, 0.0), scale=1.0, axis="z"):
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return scale * P @ R.T + np.array(shift)


# ------------------------------------------------------- basic shapes ----
def test_straight_line_unknot():
    r = knot_report(straight())
    assert not r.knotted and r.alexander == (1,) and r.determinant == 1
    assert r.n_crossings_raw == 0 and r.knot_type == "unknot"
    assert r.knot_core_length == 0.0 and r.core_interval is None


def test_r1_kink_unknot():
    P = kink()
    r = knot_report(P)
    assert r.n_crossings_raw == 1 == len(planar_diagram(P).crossings)
    assert not r.knotted and r.n_crossings_reduced == 0


@pytest.mark.parametrize("over", [True, False])
def test_coil_unknot(over):
    P = coil(over)
    r = knot_report(P)
    assert r.n_crossings_raw == 2
    assert not r.knotted and r.knot_type == "unknot" and r.n_crossings_reduced == 0
    assert not r.ambiguous


def test_trefoil():
    P = open_knot("trefoil")
    r = knot_report(P)
    assert isinstance(r, KnotReport)
    assert r.knotted and r.knot_type == "trefoil"
    assert r.alexander == (1, -1, 1) and r.determinant == 3
    assert r.n_crossings_raw == 3 and r.n_crossings_reduced == 3
    assert not r.ambiguous and is_knotted(P)


def test_trefoil_mirror():
    P = open_knot("trefoil")
    P[:, 2] *= -1
    r = knot_report(P)
    assert r.knotted and r.alexander == (1, -1, 1)
    # Signs flip under mirroring.
    s1 = sorted(c.sign for c in planar_diagram(open_knot("trefoil")).crossings)
    s2 = sorted(c.sign for c in planar_diagram(P).crossings)
    assert s1 == [1, 1, 1] and s2 == [-1, -1, -1] or s1 == [-1, -1, -1] and s2 == [1, 1, 1]


def test_figure_eight():
    r = knot_report(open_knot("figure-eight"))
    assert r.knotted and r.knot_type == "figure-eight"
    assert r.alexander == (1, -3, 1) and r.determinant == 5
    P = open_knot("figure-eight")
    P[:, 2] *= -1
    assert knot_report(P).alexander == (1, -3, 1)


def test_crossing_sequence():
    d = planar_diagram(open_knot("trefoil"))
    seq = crossing_sequence(d)
    assert len(seq) == 6
    assert [x[2] for x in seq] in (["over", "under"] * 3, ["under", "over"] * 3)  # alternating
    assert all(seq[k][0] <= seq[k + 1][0] for k in range(5))


# --------------------------------------------------------- invariance ----
@pytest.mark.parametrize("kind,alex", [("trefoil", (1, -1, 1)), ("figure-eight", (1, -3, 1))])
def test_invariance(kind, alex):
    P = open_knot(kind)
    variants = {
        "rigid": rigid(P),
        "scaled": rigid(P, angle=-2.0, scale=2.5),
        "reversed": P[::-1].copy(),
        "n40": resample(P, 40) if kind == "trefoil" else resample(P, 80),
        "n200": resample(P, 200),
        "n500": resample(P, 500),
    }
    rng = np.random.default_rng(0)
    for k in range(5):
        variants[f"noise{k}"] = P + rng.normal(scale=0.001, size=P.shape)  # 1 mm noise on a ~10 cm knot
    for name, Q in variants.items():
        r = knot_report(Q)
        assert r.alexander == alex, name
        assert not r.ambiguous, name


def test_unknot_invariance():
    rng = np.random.default_rng(1)
    for P in (kink(), coil(True), coil(False)):
        for Q in (rigid(P), P[::-1].copy(), resample(P, 60), P + rng.normal(scale=3e-4, size=P.shape)):
            assert not is_knotted(Q)


# ---------------------------------------------------------- knot core ----
def test_core_unknot_is_none():
    assert knot_core(straight()) is None
    assert knot_core(coil()) is None
    assert knot_report(kink()).knot_core_length == 0.0


def test_core_contains_crossings():
    P = open_knot("trefoil")
    r = knot_report(P)
    s0, s1 = r.core_interval
    assert np.isclose(r.knot_core_length, s1 - s0) and r.knot_core_length > 0
    assert knot_core(P) == pytest.approx((s0, s1))
    d = planar_diagram(P)
    assert len(d.crossings) == 3
    tol = 0.01  # sampling resolution ~4 mm
    # Every under-pass lies in the core. An over-pass at the very end of the
    # knotted region may be cut off: the over-the-top closing chord then
    # passes over that spot instead, so the sub-arc stays knotted.
    for c in d.crossings:
        assert s0 - tol <= c.under_s <= s1 + tol
    n_over_in = sum(s0 - tol <= c.over_s <= s1 + tol for c in d.crossings)
    assert n_over_in >= 1
    # The core's span covers all three crossing points in the plane: their
    # projections lie within the convex region swept by the core sub-arc.
    i0, i1 = np.searchsorted(d.arc_length, [s0, s1])
    sub = P[i0:i1 + 1, :2]
    for c in d.crossings:
        assert np.min(np.linalg.norm(sub - c.point, axis=1)) < 0.01
    # The core sub-arc alone is knotted; it lies inside the knotted part, not the tails.
    assert 0.25 < s0 and s1 < d.length - 0.25


def test_core_tighter_knot_shorter():
    loose = knot_report(open_knot("trefoil", scale=0.025))
    tight = knot_report(open_knot("trefoil", scale=0.012))
    assert loose.knotted and tight.knotted
    assert tight.knot_core_length < 0.7 * loose.knot_core_length


def test_core_stable_to_noise():
    P = open_knot("trefoil")
    base = knot_report(P).knot_core_length
    rng = np.random.default_rng(3)
    for _ in range(5):
        L = knot_report(P + rng.normal(scale=0.0003, size=P.shape)).knot_core_length
        assert abs(L - base) < 0.15 * base


# ------------------------------------------------------ algebra / misc ----
def test_alexander_exact_matches_fft():
    code, _ = closed_gauss_code(open_knot("figure-eight"), "over")
    M0, M1 = alexander_matrix(code)
    a, b = M0[:-1, :-1], M1[:-1, :-1]
    assert _poly_det(a, b) == _poly_det_exact(a, b)


def test_reduction_preserves_alexander():
    for P in (open_knot("trefoil"), open_knot("figure-eight"), coil(), kink()):
        code, _ = closed_gauss_code(P, "over")
        red = reduce_gauss(code)
        assert red.n_crossings <= code.n_crossings
        assert alexander_polynomial(red) == alexander_polynomial(code)


def test_gauss_code_r1_r2_combinatorial():
    # 0o 0u -> R1 -> empty
    assert reduce_gauss(GaussCode([(0, True), (0, False)], {0: 1})).n_crossings == 0
    # strand passes over another twice: 0o 1o ... 1u 0u  (R2)
    code = GaussCode([(0, True), (1, True), (1, False), (0, False)], {0: 1, 1: -1})
    assert reduce_gauss(code).n_crossings == 0
    # standard trefoil code 1o 2u 3o 1u 2o 3u: irreducible
    tre = GaussCode([(1, True), (2, False), (3, True), (1, False), (2, True), (3, False)], {1: 1, 2: 1, 3: 1})
    assert reduce_gauss(tre).n_crossings == 3
    assert alexander_polynomial(tre) == (1, -1, 1)
    assert knot_determinant((1, -1, 1)) == 3 and knot_determinant((1, -3, 1)) == 5


def test_zero_and_tiny_inputs():
    assert knot_report(np.zeros((1, 3))).alexander == (1,)
    assert not is_knotted(np.array([[0, 0, 0], [1, 0, 0.0]]))
    with pytest.raises(ValueError):
        knot_report(np.zeros((5, 2)))


def test_degenerate_vertex_crossing_perturbed():
    # Polyline whose later segment passes exactly through an earlier vertex.
    P = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0.1], [1, -1, 0.1], [3, -1, 0.1]], float)
    code, curve = closed_gauss_code(P, "over")
    assert code.perturbed
    r = knot_report(P)
    assert not r.knotted and r.perturbed


def test_ambiguous_when_end_tucked_in():
    # Trefoil cut open inside the knot, no tails: an end lies inside a loop,
    # so over- and under-closure disagree.
    t = np.linspace(0.52 + 0.3, 0.52 + 2 * np.pi - 0.3, 200)
    P = np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], 1)
    r = knot_report(P * np.array([0.02, 0.02, 0.01]))
    assert r.ambiguous and r.alexander != r.alexander_under


def test_closure_polyline():
    P = open_knot("trefoil")
    C = closure_polyline(P)
    assert C.shape == (len(P) + 2, 3) and C[-1, 2] > P[:, 2].max()
    assert closure_polyline(P, "under")[-1, 2] < P[:, 2].min()


def test_performance():
    P = open_knot("trefoil", n=200)
    knot_report(P)  # warm-up
    times = []
    for _ in range(10):
        t = time.perf_counter()
        knot_report(P)
        times.append(time.perf_counter() - t)
    assert np.median(times) < 0.03  # target 20 ms; margin for slow CI
