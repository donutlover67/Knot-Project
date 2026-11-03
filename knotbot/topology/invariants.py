"""Knot invariants of an open rope centerline (pure numpy).

Pipeline
--------
1. **Closure.** The knot type of an *open* curve is not defined until the two
   ends are joined; different closures can give different knot types (e.g. a
   tail tucked half-way through a loop). We use the *over-the-top* closure:
   from each end go straight up to a height far above the rope, then join the
   two raised ends by a straight segment. In the xy projection the vertical
   pieces collapse to the end points and the closing segment is the straight
   chord B -> A, which is the over strand at every crossing it makes with the
   rope. Any closing path that stays above the rope's highest point gives the
   same knot (the half-space above the rope is contractible and empty), so e.g.
   "extend radially outward at the top and join around a big circle" is the
   same knot. For our scope (one loose overhand, tails lying flat on the
   table, pointing away from the knot) this closure is the natural one.
   As a second opinion we also compute the *under-the-table* closure (ends go
   straight down, chord underneath everything). If the two disagree the knot
   type of the open rope is closure-dependent and we report it "ambiguous".

2. **Gauss code.** Crossings of the closed projection are found with a
   vectorised segment-intersection test. Each crossing yields two passes
   (over, under) with a position along the closed curve; sorting the passes
   gives the cyclic Gauss code. Crossing signs follow
   knotbot.topology.diagram: sign = +1 iff cross2d(d_over, d_under) > 0.

3. **Reidemeister I / II reduction** on the Gauss code (purely combinatorial,
   valid on S^2 for any code coming from a planar curve): a crossing whose two
   passes are cyclically adjacent is a kink (R1); two crossings whose passes
   are adjacent on two strands, with the same strand over at both, bound a
   bigon (R2). Reduction never changes the knot type.

4. **Alexander polynomial** from the (reduced) code: Alexander matrix
   (crossings x arcs, Fox-calculus rows ``t, 1-t, -1``), delete one row and
   one column, determinant as an integer polynomial. The determinant is
   evaluated at roots of unity in a batched numpy call and turned into
   coefficients with an FFT (exactness checked by rounding residuals); if the
   check fails an exact integer path (fraction-free Bareiss at integer points
   + exact Lagrange interpolation) is used. Normalised up to +-t^k with a
   positive leading coefficient: unknot (1,), trefoil (1,-1,1),
   figure-eight (1,-3,1). knot determinant = |Delta(-1)|.

   Delta = 1 does not prove the curve is unknotted in general (there are
   nontrivial knots with trivial Alexander polynomial), but proof-level knot
   recognition is out of scope; for a single overhand (trefoil) and the
   states reachable while untying it the check is adequate.

Numerical degeneracy (a crossing exactly at a vertex, collinear overlapping
segments, nearly tangent strands) is handled by re-running on a copy of the
curve with a tiny deterministic (seeded) xy perturbation, with increasing
amplitude, up to a few times; `GaussCode.perturbed` records that it happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import numpy as np

# Pass = (crossing id, is_over)
Pass = tuple[int, bool]

_EPS_T = 1e-9  # segment-parameter tolerance for "hit at a vertex"
_EPS_PAR = 1e-10  # relative |cross(r_i, r_j)| below which segments count as parallel


# ------------------------------------------------------------ Gauss code ----
@dataclass
class GaussCode:
    """Cyclic Gauss code of a closed knot diagram.

    `seq` lists the passes in order along the closed curve; every crossing id
    appears exactly twice (once over, once under). `signs[cid]` is +1 / -1.
    """

    seq: list[Pass]
    signs: dict[int, int]
    perturbed: bool = False
    # Arc-length position along the rope of each pass in `seq` (None for
    # passes on the closing segment). Informational only.
    s: list[Optional[float]] = field(default_factory=list)

    @property
    def n_crossings(self) -> int:
        return len(self.signs)


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _arc_length(points: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


# -------------------------------------------------- open-curve crossings ----
class OpenCurve:
    """Precomputed self-crossings of an open polyline's projection.

    Built once per centerline; closed Gauss codes of the whole rope or of any
    sub-arc ``[i0, i1]`` (vertex indices) are then assembled from the stored
    rope/rope crossings plus the crossings of the closing chord, which costs
    O(N) per query. This is what makes the knot-core search fast.
    """

    def __init__(self, points: np.ndarray):
        P = np.asarray(points, dtype=float)
        if P.ndim != 2 or P.shape[1] != 3:
            raise ValueError("centerline must be (N, 3)")
        # Drop consecutive duplicate points (zero-length segments).
        if len(P) > 1:
            keep = np.concatenate([[True], np.any(np.abs(np.diff(P, axis=0)) > 0, axis=1)])
            P = P[keep]
        self.P = P
        self.s = _arc_length(P)
        self.degenerate = False
        n = len(P) - 1  # segments
        self.I = np.zeros(0, int)
        self.J = np.zeros(0, int)
        self.TI = np.zeros(0)
        self.TJ = np.zeros(0)
        self.i_over = np.zeros(0, bool)
        self.sign = np.zeros(0, int)
        if n < 3:
            return
        xy = P[:, :2]
        p = xy[:-1]
        r = xy[1:] - xy[:-1]
        I, J = np.triu_indices(n, k=2)
        lo = np.minimum(xy[:-1], xy[1:])
        hi = np.maximum(xy[:-1], xy[1:])
        ok = np.all((lo[I] <= hi[J]) & (lo[J] <= hi[I]), axis=1)
        I, J = I[ok], J[ok]
        if len(I) == 0:
            return
        rxs = _cross2(r[I], r[J])
        qp = p[J] - p[I]
        norm = np.linalg.norm(r[I], axis=1) * np.linalg.norm(r[J], axis=1)
        par = np.abs(rxs) <= _EPS_PAR * norm
        if np.any(par):
            # Parallel pairs whose bounding boxes overlap: degenerate only if collinear.
            d = np.abs(_cross2(qp[par], r[I][par])) / np.maximum(np.linalg.norm(r[I][par], axis=1), 1e-300)
            if np.any(d <= 1e-9 * max(1.0, float(np.ptp(xy)))):
                self.degenerate = True
        nz = ~par
        I, J, rxs, qp = I[nz], J[nz], rxs[nz], qp[nz]
        t = _cross2(qp, r[J]) / rxs
        u = _cross2(qp, r[I]) / rxs
        near = (t > -_EPS_T) & (t < 1 + _EPS_T) & (u > -_EPS_T) & (u < 1 + _EPS_T)
        if np.any(near):
            tn, un = t[near], u[near]
            edge = (np.abs(tn) < _EPS_T) | (np.abs(tn - 1) < _EPS_T) | (np.abs(un) < _EPS_T) | (np.abs(un - 1) < _EPS_T)
            if np.any(edge):
                self.degenerate = True
        hit = (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
        I, J, t, u = I[hit], J[hit], t[hit], u[hit]
        zi = P[I, 2] + t * (P[I + 1, 2] - P[I, 2])
        zj = P[J, 2] + u * (P[J + 1, 2] - P[J, 2])
        if np.any(np.abs(zi - zj) < 1e-12):
            self.degenerate = True  # strands touch in 3D: over/under undefined
        i_over = zi >= zj
        d_over = np.where(i_over[:, None], r[I], r[J])
        d_under = np.where(i_over[:, None], r[J], r[I])
        self.I, self.J, self.TI, self.TJ = I, J, t, u
        self.i_over = i_over
        self.sign = np.where(_cross2(d_over, d_under) > 0, 1, -1)

    @property
    def n_raw(self) -> int:
        return int(len(self.I))

    # ---------------------------------------------------------------------
    def gauss(self, i0: int = 0, i1: Optional[int] = None, closure: str = "over") -> GaussCode:
        """Closed Gauss code of the sub-arc P[i0..i1] (default: whole rope).

        closure: "over" (chord above everything) or "under" (chord below).
        """
        P = self.P
        if i1 is None:
            i1 = len(P) - 1
        if i1 - i0 < 1:
            return GaussCode([], {})
        # Rope/rope crossings with both segments inside [i0, i1-1].
        m = (self.I >= i0) & (self.J <= i1 - 1)
        I, J, TI, TJ = self.I[m], self.J[m], self.TI[m], self.TJ[m]
        iov, sg = self.i_over[m], self.sign[m]
        pos_i = I + TI
        pos_j = J + TJ
        k = len(I)
        # Chord from B = P[i1] to A = P[i0]; skip the two adjacent segments.
        A, B = P[i0, :2], P[i1, :2]
        ch = A - B
        seg_lo, seg_hi = i0 + 1, i1 - 2
        cpos = np.zeros(0)
        cu = np.zeros(0)
        csign = np.zeros(0, int)
        if seg_hi >= seg_lo and np.dot(ch, ch) > 0:
            idx = np.arange(seg_lo, seg_hi + 1)
            p = P[idx, :2]
            r = P[idx + 1, :2] - p
            rxs = _cross2(r, ch[None, :])
            okp = np.abs(rxs) > 1e-300
            qp = B[None, :] - p
            with np.errstate(divide="ignore", invalid="ignore"):
                t = _cross2(qp, ch[None, :]) / rxs
                u = _cross2(qp, r) / rxs
            hit = okp & (t >= 0) & (t < 1) & (u > 0) & (u < 1)
            idx, t, u, r = idx[hit], t[hit], u[hit], r[hit]
            cpos = idx + t
            cu = u
            # chord over: sign = cross(ch, r); chord under: cross(r, ch)
            c = _cross2(np.broadcast_to(ch, r.shape), r)
            csign = np.where((c > 0) if closure == "over" else (c < 0), 1, -1)
        nch = len(cpos)
        # Passes: (position key, crossing id, is_over, s)
        L = float(i1)  # chord positions are L + u (u along the chord from B to A)
        keys = np.concatenate([pos_i, pos_j, cpos, L + cu])
        cids = np.concatenate([np.arange(k), np.arange(k), k + np.arange(nch), k + np.arange(nch)])
        chord_over = closure == "over"
        overs = np.concatenate([iov, ~iov, np.full(nch, not chord_over), np.full(nch, chord_over)])
        order = np.argsort(keys, kind="stable")
        seq = [(int(cids[o]), bool(overs[o])) for o in order]
        signs = {int(i): int(v) for i, v in enumerate(np.concatenate([sg, csign]))}
        ks = keys[order]
        ss = []
        for kk in ks:
            if kk < L:
                a = int(np.floor(kk))
                ss.append(float(self.s[a] + (kk - a) * (self.s[a + 1] - self.s[a]) - self.s[i0]))
            else:
                ss.append(None)
        return GaussCode(seq, signs, s=ss)

    def chord_degenerate(self, i0: int = 0, i1: Optional[int] = None) -> bool:
        """True if the closing chord passes (numerically) through a rope vertex
        or runs along a rope segment."""
        P = self.P
        if i1 is None:
            i1 = len(P) - 1
        if i1 - i0 < 3:
            return False
        A, B = P[i0, :2], P[i1, :2]
        ch = A - B
        lc = float(np.linalg.norm(ch))
        if lc == 0:
            return True
        V = P[i0 + 1:i1, :2] - B
        along = (V @ ch) / lc ** 2
        dist = np.abs(_cross2(V, np.broadcast_to(ch, V.shape))) / lc
        scale = max(1.0, float(np.ptp(P[:, :2])))
        return bool(np.any((dist < 1e-9 * scale) & (along > -1e-9) & (along < 1 + 1e-9)))


def closed_gauss_code(points: np.ndarray, closure: str = "over", max_retries: int = 4) -> tuple[GaussCode, OpenCurve]:
    """Gauss code of the closed rope, retrying with a tiny deterministic
    perturbation if the projection is numerically degenerate."""
    P = np.asarray(points, dtype=float)
    curve = OpenCurve(P)
    perturbed = False
    if curve.degenerate or curve.chord_degenerate():
        scale = max(float(np.ptp(P[:, :2])) if len(P) else 1.0, 1e-6)
        rng = np.random.default_rng(12345)
        for attempt in range(max_retries):
            amp = scale * 1e-7 * (10.0 ** attempt)
            Q = P.copy()
            Q[:, :2] += rng.normal(scale=amp, size=(len(P), 2))
            c2 = OpenCurve(Q)
            curve, perturbed = c2, True
            if not (c2.degenerate or c2.chord_degenerate()):
                break
    code = curve.gauss(closure=closure)
    code.perturbed = perturbed
    return code, curve


# --------------------------------------------------- Reidemeister moves ----
def _remove(code: GaussCode, cids: set[int]) -> GaussCode:
    keep = [k for k, p in enumerate(code.seq) if p[0] not in cids]
    return GaussCode([code.seq[k] for k in keep],
                     {c: v for c, v in code.signs.items() if c not in cids},
                     code.perturbed,
                     [code.s[k] for k in keep] if len(code.s) == len(code.seq) else [])


def reduce_gauss(code: GaussCode) -> GaussCode:
    """Apply Reidemeister I and simple II moves until none applies.

    R1: a crossing whose two passes are cyclically adjacent (a kink).
    R2: crossings a != b with passes adjacent in two different places of the
    sequence (four distinct positions), the same strand over at both, i.e.
    one strand passes over the other twice in a row with nothing in between.
    """
    while True:
        seq = code.seq
        m = len(seq)
        if m == 0:
            return code
        changed = False
        # R1
        for k in range(m):
            a, b = seq[k], seq[(k + 1) % m]
            if a[0] == b[0]:
                code = _remove(code, {a[0]})
                changed = True
                break
        if changed:
            continue
        # R2: adjacent pairs keyed by unordered crossing pair.
        pairs: dict[frozenset, list[tuple[int, bool]]] = {}
        for k in range(m):
            a, b = seq[k], seq[(k + 1) % m]
            if a[1] == b[1]:  # same over/under flag on both passes of this strand piece
                pairs.setdefault(frozenset((a[0], b[0])), []).append((k, a[1]))
        for key, lst in pairs.items():
            if len(lst) < 2:
                continue
            for x in range(len(lst)):
                for y in range(x + 1, len(lst)):
                    (k1, f1), (k2, f2) = lst[x], lst[y]
                    if f1 == f2:
                        continue
                    pos = {k1, (k1 + 1) % m, k2, (k2 + 1) % m}
                    if len(pos) == 4:
                        code = _remove(code, set(key))
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
        if not changed:
            return code


# ------------------------------------------------- Alexander polynomial ----
def alexander_matrix(code: GaussCode) -> tuple[np.ndarray, np.ndarray]:
    """Alexander matrix M(t) = M0 + t*M1 (crossings x arcs), integer arrays."""
    seq = code.seq
    n = code.n_crossings
    M0 = np.zeros((n, n), dtype=np.int64)
    M1 = np.zeros((n, n), dtype=np.int64)
    if n == 0:
        return M0, M1
    row = {c: i for i, c in enumerate(sorted(code.signs))}
    m = len(seq)
    first_under = next(k for k, p in enumerate(seq) if not p[1])
    start = (first_under + 1) % m
    arc = 0
    for step in range(m):
        cid, over = seq[(start + step) % m]
        r = row[cid]
        pos = code.signs[cid] > 0
        if over:
            if pos:  # 1 - t
                M0[r, arc] += 1
                M1[r, arc] -= 1
            else:  # t - 1
                M0[r, arc] -= 1
                M1[r, arc] += 1
        else:
            a_in = arc
            arc = (arc + 1) % n
            a_out = arc
            if pos:  # in: t, out: -1
                M1[r, a_in] += 1
                M0[r, a_out] -= 1
            else:  # in: 1, out: -t
                M0[r, a_in] += 1
                M1[r, a_out] -= 1
    return M0, M1


def _bareiss_det(A: list[list[int]]) -> int:
    n = len(A)
    if n == 0:
        return 1
    A = [row[:] for row in A]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            sw = next((i for i in range(k + 1, n) if A[i][k] != 0), None)
            if sw is None:
                return 0
            A[k], A[sw] = A[sw], A[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // prev
        prev = A[k][k]
    return sign * A[n - 1][n - 1]


def _poly_det_exact(M0: np.ndarray, M1: np.ndarray) -> list[int]:
    """Exact integer coefficients of det(M0 + t M1), degree <= n."""
    n = M0.shape[0]
    xs = list(range(-(n // 2), n - n // 2 + 1))  # n+1 distinct integers
    ys = []
    for x in xs:
        A = (M0 + x * M1).tolist()
        ys.append(_bareiss_det([[int(v) for v in r] for r in A]))
    # Lagrange interpolation with exact fractions -> coefficients.
    coef = [Fraction(0)] * (n + 1)
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        if yi == 0:
            continue
        basis = [Fraction(1)]
        denom = 1
        for j, xj in enumerate(xs):
            if j == i:
                continue
            basis = [Fraction(0)] + basis  # multiply by t
            for d in range(len(basis) - 1):
                basis[d] -= xj * basis[d + 1]
            denom *= (xi - xj)
        for d in range(len(basis)):
            coef[d] += yi * basis[d] / denom
    out = []
    for c in coef:
        if c.denominator != 1:
            raise ArithmeticError("non-integer Alexander coefficient")
        out.append(int(c.numerator))
    return out


def _poly_det(M0: np.ndarray, M1: np.ndarray) -> list[int]:
    """Coefficients (low -> high) of det(M0 + t M1) via roots of unity + FFT,
    with an exact fallback."""
    n = M0.shape[0]
    if n == 0:
        return [1]
    m = 1
    while m < n + 1:
        m *= 2
    if n <= 40:
        w = np.exp(2j * np.pi * np.arange(m) / m)
        mats = M0[None].astype(complex) + w[:, None, None] * M1[None].astype(complex)
        dets = np.linalg.det(mats)
        c = np.fft.fft(dets) / m
        cr = np.round(c.real)
        if np.max(np.abs(c - cr)) < 1e-6 and np.max(np.abs(cr)) < 2 ** 50:
            return [int(v) for v in cr[: n + 1]]
    return _poly_det_exact(M0, M1)


def normalize_poly(coefs) -> tuple[int, ...]:
    """Strip +-t^k: drop zero low/high coefficients, make leading coefficient > 0."""
    c = list(coefs)
    while c and c[-1] == 0:
        c.pop()
    while c and c[0] == 0:
        c.pop(0)
    if not c:
        return (0,)
    if c[-1] < 0:
        c = [-v for v in c]
    return tuple(c[::-1])  # high -> low, e.g. trefoil (1, -1, 1)


def alexander_polynomial(code: GaussCode) -> tuple[int, ...]:
    """Normalised Alexander polynomial, coefficients from highest degree down."""
    n = code.n_crossings
    if n <= 1:
        return (1,)
    M0, M1 = alexander_matrix(code)
    return normalize_poly(_poly_det(M0[:-1, :-1], M1[:-1, :-1]))


def knot_determinant(alex: tuple[int, ...]) -> int:
    """|Delta(-1)|."""
    d = len(alex) - 1
    return abs(sum(c * (-1) ** (d - i) for i, c in enumerate(alex)))


KNOWN = {(1,): "unknot", (1, -1, 1): "trefoil", (1, -3, 1): "figure-eight"}


def classify(alex: tuple[int, ...]) -> str:
    return KNOWN.get(tuple(alex), "other")


def closure_polyline(points: np.ndarray, closure: str = "over", height: Optional[float] = None) -> np.ndarray:
    """Explicit 3D closed polygon of the closure (for plotting / documentation).

    Returns the rope points followed by B raised (or lowered), A raised (or
    lowered); the polygon closes back to the first point.
    """
    P = np.asarray(points, dtype=float)
    ext = max(float(np.ptp(P, axis=0).max()), 1e-3)
    if height is None:
        height = (P[:, 2].max() + 10 * ext) if closure == "over" else (P[:, 2].min() - 10 * ext)
    A, B = P[0].copy(), P[-1].copy()
    A[2] = B[2] = height
    return np.vstack([P, B, A])
