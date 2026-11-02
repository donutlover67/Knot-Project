"""Public "is the knot still there?" check and knot-size metrics.

    knot_report(centerline) -> KnotReport
    is_knotted(centerline) -> bool
    knot_core(centerline) -> (s_start, s_end) | None
    crossing_sequence(diagram) -> list of passes along the rope

All functions take an ordered (N, 3) rope centerline in meters (end A first).
See knotbot.topology.invariants for the closure / invariant details.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from knotbot.core.types import Diagram
from knotbot.topology.invariants import (
    GaussCode,
    OpenCurve,
    alexander_polynomial,
    classify,
    closed_gauss_code,
    knot_determinant,
    reduce_gauss,
)


@dataclass
class KnotReport:
    knotted: bool  # Alexander polynomial of the over-the-top closure != 1
    alexander: tuple[int, ...]  # normalised, highest degree first; unknot (1,)
    determinant: int  # |Delta(-1)|; 1 unknot, 3 trefoil, 5 figure-eight
    n_crossings_raw: int  # crossings of the open rope's projection
    n_crossings_closed: int  # plus crossings of the closing chord
    n_crossings_reduced: int  # after Reidemeister I/II reduction
    knot_core_length: float  # m; 0.0 if unknotted
    core_interval: Optional[tuple[float, float]]  # arc lengths from end A
    ambiguous: bool  # over- and under-closure give different knot types
    knot_type: str  # "unknot", "trefoil", "figure-eight", "other"
    alexander_under: tuple[int, ...] = (1,)  # same, under-the-table closure
    perturbed: bool = False  # degenerate projection resolved by perturbation


def _knot_of(code: GaussCode) -> tuple[tuple[int, ...], GaussCode]:
    red = reduce_gauss(code)
    if red.n_crossings < 3:  # every nontrivial knot diagram has >= 3 crossings
        return (1,), red
    return alexander_polynomial(red), red


def _sub_knotted(curve: OpenCurve, i0: int, i1: int) -> bool:
    if i1 - i0 < 3:
        return False
    red = reduce_gauss(curve.gauss(i0, i1, "over"))
    if red.n_crossings < 3:
        return False
    return alexander_polynomial(red) != (1,)


def _bisect_last_true(pred, lo: int, hi: int) -> int:
    """pred(lo) True, pred(hi) False -> some k with pred(k) True, pred(k+1) False."""
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if pred(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _core_indices(curve: OpenCurve) -> Optional[tuple[int, int]]:
    """Shortest knotted sub-arc [i0, i1] (vertex indices), greedy bisection.

    The predicate "sub-arc is knotted" is not strictly monotone in the end
    points, so bisection finds a local boundary; we run two shrink orders
    (start-first, end-first), each twice, and keep the shorter result.
    """
    N = len(curve.P)
    last = N - 1
    if not _sub_knotted(curve, 0, last):
        return None
    best = (0, last)
    for start_first in (True, False):
        i0, i1 = 0, last
        for _ in range(2):
            for which in ((0, 1) if start_first else (1, 0)):
                if which == 0:  # move the start forward
                    i0 = _bisect_last_true(lambda k: _sub_knotted(curve, k, i1), i0, i1)
                else:  # move the end backward: largest shrink keeping knotted
                    k = _bisect_last_true(lambda k: _sub_knotted(curve, i0, i1 - k), 0, i1 - i0)
                    i1 = i1 - k
        if (curve.s[i1] - curve.s[i0]) < (curve.s[best[1]] - curve.s[best[0]]):
            best = (i0, i1)
    return best


def _prepare(centerline: np.ndarray) -> np.ndarray:
    c = np.asarray(centerline, dtype=float)
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError(f"centerline must be (N, 3), got {c.shape}")
    return c


def knot_report(centerline: np.ndarray) -> KnotReport:
    c = _prepare(centerline)
    code, curve = closed_gauss_code(c, "over")
    alex, red = _knot_of(code)
    code_u = curve.gauss(closure="under")
    alex_u, _ = _knot_of(code_u)
    knotted = alex != (1,)
    core = _core_indices(curve) if knotted else None
    if core is None:
        interval, length = None, 0.0
    else:
        interval = (float(curve.s[core[0]]), float(curve.s[core[1]]))
        length = interval[1] - interval[0]
    return KnotReport(
        knotted=knotted,
        alexander=alex,
        determinant=knot_determinant(alex),
        n_crossings_raw=curve.n_raw,
        n_crossings_closed=code.n_crossings,
        n_crossings_reduced=red.n_crossings,
        knot_core_length=float(length),
        core_interval=interval,
        ambiguous=alex != alex_u,
        knot_type=classify(alex),
        alexander_under=alex_u,
        perturbed=code.perturbed,
    )


def is_knotted(centerline: np.ndarray) -> bool:
    code, _ = closed_gauss_code(_prepare(centerline), "over")
    return _knot_of(code)[0] != (1,)


def knot_core(centerline: np.ndarray) -> Optional[tuple[float, float]]:
    """Shortest sub-arc [s_start, s_end] (arc length from end A, meters) that,
    closed over the top by itself, is still knotted; None if unknotted."""
    code, curve = closed_gauss_code(_prepare(centerline), "over")
    if _knot_of(code)[0] == (1,):
        return None
    core = _core_indices(curve)
    if core is None:
        return None
    return float(curve.s[core[0]]), float(curve.s[core[1]])


def crossing_sequence(diagram: Diagram) -> list[tuple[float, int, str, int]]:
    """Passes along the open rope: (s, crossing index, "over"/"under", sign)."""
    return [(s, i, "over" if over else "under", diagram.crossings[i].sign)
            for s, i, over in diagram.passes()]
