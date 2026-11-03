"""Planar (table-plane) diagram of an ordered 3D rope centerline.

The rope is projected onto the xy plane. Every pair of non-adjacent segments
whose projections intersect gives a crossing; the strand with the larger
interpolated z at the intersection is the over strand.

Crossing sign convention: with both strands oriented along increasing arc
length, sign = +1 if cross2d(over_direction, under_direction) > 0, else -1.
"""

from __future__ import annotations

import numpy as np

from knotbot.core.types import Crossing, Diagram


def arc_length(points: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def segment_intersections(xy: np.ndarray) -> list[tuple[int, int, float, float]]:
    """All proper intersections between non-adjacent segments of a 2D polyline.

    Returns (i, j, ti, tj) with i < j - 1: segment i (xy[i] -> xy[i+1]) meets
    segment j at parameters ti, tj in [0, 1).
    """
    p = xy[:-1]
    r = xy[1:] - xy[:-1]
    n = len(p)
    if n < 3:
        return []
    # Pairwise (i, j) with j >= i + 2.
    I, J = np.triu_indices(n, k=2)
    # Bounding-box prefilter.
    lo = np.minimum(xy[:-1], xy[1:])
    hi = np.maximum(xy[:-1], xy[1:])
    ok = np.all((lo[I] <= hi[J]) & (lo[J] <= hi[I]), axis=1)
    I, J = I[ok], J[ok]
    if len(I) == 0:
        return []
    rxs = _cross2(r[I], r[J])
    qp = p[J] - p[I]
    nz = np.abs(rxs) > 1e-15
    I, J, rxs, qp = I[nz], J[nz], rxs[nz], qp[nz]
    t = _cross2(qp, r[J]) / rxs
    u = _cross2(qp, r[I]) / rxs
    hit = (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
    return [(int(i), int(j), float(a), float(b)) for i, j, a, b in zip(I[hit], J[hit], t[hit], u[hit])]


def planar_diagram(centerline: np.ndarray) -> Diagram:
    """Build the planar diagram of an ordered (N, 3) centerline."""
    c = np.asarray(centerline, dtype=float)
    s = arc_length(c)
    crossings: list[Crossing] = []
    for i, j, ti, tj in segment_intersections(c[:, :2]):
        pi = c[i] + ti * (c[i + 1] - c[i])
        pj = c[j] + tj * (c[j + 1] - c[j])
        si = s[i] + ti * (s[i + 1] - s[i])
        sj = s[j] + tj * (s[j + 1] - s[j])
        di = c[i + 1, :2] - c[i, :2]
        dj = c[j + 1, :2] - c[j, :2]
        if pi[2] >= pj[2]:
            over_s, under_s, d_over, d_under, gap = si, sj, di, dj, pi[2] - pj[2]
        else:
            over_s, under_s, d_over, d_under, gap = sj, si, dj, di, pj[2] - pi[2]
        sign = 1 if _cross2(d_over, d_under) > 0 else -1
        crossings.append(Crossing(point=pi[:2].copy(), over_s=float(over_s), under_s=float(under_s),
                                  sign=sign, height_gap=float(gap)))
    return Diagram(centerline=c, arc_length=s, crossings=crossings)
