"""Generator of varied loose overhand knot starting shapes (pure numpy).

The output is an ordered 3D rope centerline (end A -> end B) for the cable
simulator to use as its initial shape before letting it settle under gravity.

Construction
------------
1. Knot body: the classic trefoil projection
   ``x = sin t + a sin 2t, y = cos t - a cos 2t`` with one outer lobe cut
   open around ``t = pi``. Cutting a lobe of a trefoil diagram and pulling the
   two cut ends away to infinity gives exactly an overhand knot. ``a`` (the
   "lobe shape") changes how big the central triangle is relative to the lobes.
2. Random affine stretch, small smooth Fourier shape noise, random mirror,
   scaled so the body's largest xy extent equals the sampled ``loop_size``.
3. Two tails leave the cut ends tangentially and turn gently away from each
   other (smooth heading profile, never perfectly straight).
4. The 2D self-intersections are found; over/under is assigned alternating
   along the rope (O, U, O, U, O, U), choosing the phase that yields the
   requested handedness (right-handed = all crossings positive, writhe +3).
5. Heights: z = radius everywhere except a smooth plateau bump on each over
   pass, so the over strand's center is ``radius + clearance * diameter``
   above the table at the crossing (clearance 1.12 -> z ~ 3.24 r).
6. Tails are trimmed so the 3D arc length equals ``rope.length``; the curve
   is resampled to equal 3D spacing; rotated and placed on the table.
7. Hard checks (reject and resample with the same seeded RNG, bounded tries):
   exactly the expected crossings, alternation, ramps long enough, min 3D
   distance between non-adjacent points >= 1.08 d, rope inside the table
   bounds with margin.

Everything is deterministic in ``seed``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from knotbot.config import RopeConfig, WorkspaceConfig, arm_can_reach
from knotbot.topology.diagram import arc_length, segment_intersections

# ------------------------------------------------------------ constants ----
N_POINTS = 400  # output samples
TAIL_MIN = 0.08  # m, minimum length of each free tail
TABLE_MARGIN = 0.025  # m, centerline keeps this far inside table_bounds (>= 2 cm)
CLEARANCE = 1.12  # over/under center distance at a crossing, in diameters
MIN_GAP = 1.08  # internal acceptance threshold for 3D separation, in diameters
PLATEAU = 0.6  # half-width of the raised plateau at an over pass, in diameters
RAMP_NOMINAL = 3.0  # ramp length from table to plateau, in diameters
RAMP_MIN = 1.5  # reject if crossings are so close the ramp gets shorter than this
MAX_TRIES = 200

# Default sampling ranges (see KnotParams).
LOOP_SIZE_RANGE = (0.07, 0.12)  # m, largest xy extent of the knot body
LOBE_SHAPE_RANGE = (2.0, 2.8)
CUT_FRAC_RANGE = (0.35, 0.75)
STRETCH_RANGE = (0.8, 1.25)
NOISE_RANGE = (0.0, 0.05)  # relative to loop size
TAIL_SPLIT_RANGE = (0.3, 0.7)
TAIL_TURN_RANGE = (np.deg2rad(15), np.deg2rad(75))  # each tail turns away from the other
TAIL_WIGGLE_RANGE = (-0.35, 0.35)  # rad, extra smooth S-bend amplitude
MAX_BODY_FRACTION = 0.6  # body never takes more than this share of the rope


@dataclass
class KnotParams:
    """Optional fixed parameters. Any field left None is sampled from the seed."""

    handedness: Optional[str] = None  # "right" (writhe +3) or "left" (writhe -3)
    loop_size: Optional[float] = None  # m, largest xy extent of the knot body
    lobe_shape: Optional[float] = None  # trefoil parameter a (bigger -> bigger central triangle)
    cut_frac: Optional[float] = None  # how much of the cut lobe is removed (0..1)
    stretch: Optional[float] = None  # affine stretch factor of the body
    stretch_angle: Optional[float] = None  # rad, axis of the stretch
    noise: Optional[float] = None  # smooth shape noise amplitude, fraction of loop_size
    mirror: Optional[bool] = None  # mirror the planar shape (handedness still enforced)
    tail_split: Optional[float] = None  # fraction of the free rope given to tail A
    tail_turns: Optional[tuple[float, float]] = None  # rad, total turn of tails A, B (away = +)
    tail_wiggles: Optional[tuple[float, float]] = None  # rad, S-bend amplitude of tails A, B
    rotation: Optional[float] = None  # rad, rotation about z
    center: Optional[tuple[float, float]] = None  # xy of the knot body centroid


@dataclass
class GeneratedKnot:
    """A generated starting shape. Arc lengths measured from end A (index 0)."""

    centerline: np.ndarray  # (M, 3), ordered end A -> end B, equal 3D spacing
    seed: int
    kind: str  # "overhand", "loop", "fake_overhand"
    is_knot: bool
    expected_crossings: int
    handedness: Optional[str]  # "right"/"left" for a knot, None otherwise
    loop_size: float  # m
    body_length: float  # m of rope inside the knot body (3D)
    tail_lengths: tuple[float, float]  # m, tail A (start) and tail B (end), 3D
    center: tuple[float, float]  # xy of the body centroid
    rotation: float  # rad
    noise: float
    params: KnotParams  # every parameter actually used (fully filled)
    pass_pattern: tuple[bool, ...]  # over (True) / under (False) of each pass along the rope
    crossing_points: np.ndarray  # (C, 2) xy
    tails_reachable: bool  # outer half of each tail reachable by at least one arm
    attempts: int = 1
    min_clearance: float = 0.0  # m, min 3D distance of non-adjacent points

    @property
    def arc_length(self) -> np.ndarray:
        return arc_length(self.centerline)

    @property
    def length(self) -> float:
        return float(self.arc_length[-1])


class _Reject(Exception):
    pass


# ------------------------------------------------------------- helpers ----
def _uniform(rng: np.random.Generator, lo_hi) -> float:
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def _resample_xy(xy: np.ndarray, spacing: float) -> np.ndarray:
    s = arc_length(xy)
    n = max(int(np.ceil(s[-1] / spacing)) + 1, 2)
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, xy[:, k]) for k in range(xy.shape[1])], axis=1)


def _resample_range(p: np.ndarray, s: np.ndarray, s0: float, s1: float, n: int) -> np.ndarray:
    u = np.linspace(s0, s1, n)
    return np.stack([np.interp(u, s, p[:, k]) for k in range(p.shape[1])], axis=1)


def _trefoil_crossing_params(a: float) -> np.ndarray:
    t = np.linspace(0.0, 2 * np.pi, 6001)
    xy = np.c_[np.sin(t) + a * np.sin(2 * t), np.cos(t) - a * np.cos(2 * t)]
    hits = segment_intersections(xy)
    ts = []
    for i, j, ti, tj in hits:
        ts += [t[i] + ti * (t[i + 1] - t[i]), t[j] + tj * (t[j + 1] - t[j])]
    return np.sort(np.array(ts))


def _diameter(xy: np.ndarray) -> float:
    sub = xy[:: max(1, len(xy) // 300)]
    d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=2)
    return float(d.max())


def _smooth_noise(rng: np.random.Generator, u: np.ndarray, amp: float, kmax: int = 4) -> np.ndarray:
    """Smooth 2D displacement along a curve parameter u in [0, 1]."""
    out = np.zeros((len(u), 2))
    for k in range(1, kmax + 1):
        for c in range(2):
            a, b = rng.normal(0, amp / k, size=2)
            out[:, c] += a * np.cos(np.pi * k * u) + b * np.sin(np.pi * k * u)
    return out


def _make_tail(start: np.ndarray, direction: np.ndarray, length: float, turn: float,
               wiggle: float, spacing: float) -> np.ndarray:
    """Tail polyline from `start` heading `direction`, total heading change `turn`.

    The heading follows a smooth step (curvature zero at the start, so the tail
    joins the body tangentially) plus an S-shaped wiggle.
    """
    n = max(int(np.ceil(length / spacing)), 2)
    u = np.linspace(0.0, 1.0, n + 1)
    h0 = np.arctan2(direction[1], direction[0])
    heading = h0 + turn * (u**2 * (3 - 2 * u)) + wiggle * np.sin(2 * np.pi * u) * u**2
    step = length / n
    d = np.c_[np.cos(heading[:-1]), np.sin(heading[:-1])] * step
    pts = start + np.vstack([[0.0, 0.0], np.cumsum(d, axis=0)])
    return pts


def _passes(xy: np.ndarray) -> tuple[list[tuple[float, int]], np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Crossing passes of a 2D polyline sorted along it.

    Returns ([(s, crossing_index)], crossing points (C,2), [(dir_i, dir_j)]) where
    dir_i belongs to the earlier strand of each crossing.
    """
    s = arc_length(xy)
    hits = segment_intersections(xy)
    passes, pts, dirs = [], [], []
    for c, (i, j, ti, tj) in enumerate(hits):
        passes.append((s[i] + ti * (s[i + 1] - s[i]), c))
        passes.append((s[j] + tj * (s[j + 1] - s[j]), c))
        pts.append(xy[i] + ti * (xy[i + 1] - xy[i]))
        dirs.append((xy[i + 1] - xy[i], xy[j + 1] - xy[j]))
    passes.sort()
    return passes, np.array(pts).reshape(-1, 2), dirs


def _z_profile(s: np.ndarray, over_s: list[float], under_s: list[float], rope: RopeConfig) -> np.ndarray:
    """z = radius plus a smooth plateau bump at every over pass."""
    d, r = rope.diameter, rope.radius
    H = CLEARANCE * d
    plateau = PLATEAU * d
    z = np.full_like(s, r)
    for so in over_s:
        others = np.abs(np.array(under_s) - so) if under_s else np.array([np.inf])
        nb = float(others.min())
        ramp = min(RAMP_NOMINAL * d, nb - plateau - 0.5 * d)
        if ramp < RAMP_MIN * d:
            raise _Reject("passes too close along the rope")
        x = np.abs(s - so)
        g = np.where(x <= plateau, 1.0,
                     np.where(x < plateau + ramp, 0.5 * (1 + np.cos(np.pi * (x - plateau) / ramp)), 0.0))
        z = np.maximum(z, r + H * g)
    return z


def _min_clearance(p: np.ndarray, d: float) -> float:
    """Min 3D distance between points more than 2 d apart along the rope."""
    s = arc_length(p)
    D = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
    far = np.abs(s[:, None] - s[None, :]) > 2 * d
    return float(D[far].min()) if far.any() else np.inf


# --------------------------------------------------------- core builder ----
def _finish(rng: np.random.Generator, body: np.ndarray, rope: RopeConfig, ws: WorkspaceConfig,
            p: KnotParams, pattern_fn, expected: int, spacing: float):
    """Attach tails, assign heights, trim, place. Returns dict of results.

    `pattern_fn(n_passes, crossing_ids, signs_if_first_over)` returns the list of
    over flags per pass along the rope.
    """
    L, d = rope.length, rope.diameter
    body_len2d = float(arc_length(body)[-1])
    free = L - body_len2d
    if free < 2 * TAIL_MIN + 0.01:
        raise _Reject("body too long for this rope")
    extra = 0.03
    tA_len = free * p.tail_split + extra
    tB_len = free * (1 - p.tail_split) + extra

    # Outward directions at the two cut ends, and turn signs away from each other.
    dA = body[0] - body[3]
    dA /= np.linalg.norm(dA)
    dB = body[-1] - body[-4]
    dB /= np.linalg.norm(dB)
    sA = -np.sign(dA[0] * (body[-1] - body[0])[1] - dA[1] * (body[-1] - body[0])[0]) or 1.0
    sB = -np.sign(dB[0] * (body[0] - body[-1])[1] - dB[1] * (body[0] - body[-1])[0]) or 1.0
    tailA = _make_tail(body[0], dA, tA_len, sA * p.tail_turns[0], p.tail_wiggles[0], spacing)
    tailB = _make_tail(body[-1], dB, tB_len, sB * p.tail_turns[1], p.tail_wiggles[1], spacing)
    xy = np.vstack([tailA[::-1], body[1:-1], tailB])
    xy = _resample_xy(xy, spacing)

    passes, cpts, dirs = _passes(xy)
    if len(cpts) != expected:
        raise _Reject(f"{len(cpts)} crossings instead of {expected}")
    s2 = arc_length(xy)
    # Where the body starts / ends on this polyline (tails carry no crossings).
    i_bs = int(np.argmin(np.linalg.norm(xy - body[0], axis=1)))
    i_be = int(np.argmin(np.linalg.norm(xy - body[-1], axis=1)))
    if not all(s2[i_bs] < ps < s2[i_be] for ps, _ in passes):
        raise _Reject("a tail crosses the rope")

    # Crossing sign if the earlier strand of crossing c is over.
    sign_first_over = []
    for di, dj in dirs:
        cr = di[0] * dj[1] - di[1] * dj[0]
        sign_first_over.append(1 if cr > 0 else -1)
    first_seen: dict[int, bool] = {}
    is_first = []
    for _, c in passes:
        is_first.append(c not in first_seen)
        first_seen[c] = True
    over = pattern_fn(len(passes), [c for _, c in passes], is_first, sign_first_over)
    over_s = [ps for (ps, _), o in zip(passes, over) if o]
    under_s = [ps for (ps, _), o in zip(passes, over) if not o]
    z = _z_profile(s2, over_s, under_s, rope)
    P = np.c_[xy, z]

    # Trim to the exact 3D length, keeping the tail split.
    s3 = arc_length(P)
    body3d = s3[i_be] - s3[i_bs]
    free3 = L - body3d
    tA = free3 * p.tail_split
    tB = free3 - tA
    if min(tA, tB) < TAIL_MIN:
        raise _Reject("tail too short")
    target = L
    for _ in range(3):  # compensate chord shortening of the final resampling
        s0 = s3[i_bs] - tA * target / L
        s1 = s3[i_be] + tB * target / L
        if s0 < 0 or s1 > s3[-1]:
            raise _Reject("tails built too short")
        Q = _resample_range(P, s3, s0, s1, N_POINTS)
        target *= L / float(arc_length(Q)[-1])

    # Clearance on a denser copy (chord sampling can hide a near miss).
    dense = _resample_range(P, s3, s0, s1, 2 * N_POINTS)
    gap = _min_clearance(dense, d)
    if gap < MIN_GAP * d:
        raise _Reject(f"strands too close ({gap * 1000:.1f} mm)")

    return dict(Q=Q, over=tuple(bool(o) for o in over), cpts=cpts, body3d=float(body3d),
                tails=(float(tA), float(tB)), body_xy=body, gap=gap)


def _place(rng: np.random.Generator, Q: np.ndarray, cpts: np.ndarray, body_centroid: np.ndarray,
           ws: WorkspaceConfig, p: KnotParams, tails_idx: tuple[slice, slice]):
    """Rotate about the body centroid and translate into the table bounds."""
    c, s_ = np.cos(p.rotation), np.sin(p.rotation)
    R = np.array([[c, -s_], [s_, c]])
    xy = (Q[:, :2] - body_centroid) @ R.T
    cp = (cpts - body_centroid) @ R.T
    (xlo, xhi), (ylo, yhi) = ws.table_bounds
    m = TABLE_MARGIN
    lo = np.array([xlo + m, ylo + m]) - xy.min(axis=0)
    hi = np.array([xhi - m, yhi - m]) - xy.max(axis=0)
    if np.any(lo > hi):
        raise _Reject("rope does not fit on the table")

    def reachable(center):
        ok = []
        for sl in tails_idx:
            pts = xy[sl] + center
            ok.append(any(arm_can_reach(ws, a, q) for q in pts for a in range(len(ws.arm_bases))))
        return all(ok)

    if p.center is not None:
        center = np.asarray(p.center, dtype=float)
        if np.any(center < lo - 1e-12) or np.any(center > hi + 1e-12):
            raise _Reject("requested center puts the rope off the table")
    else:
        center = None
        for _ in range(20):
            cand = rng.uniform(lo, hi)
            if reachable(cand):
                center = cand
                break
        if center is None:
            center = rng.uniform(lo, hi)
    out = Q.copy()
    out[:, :2] = xy + center
    return out, cp + center, center, reachable(center)


def _tail_slices(Q: np.ndarray, tails: tuple[float, float]) -> tuple[slice, slice]:
    s = arc_length(Q)
    iA = int(np.searchsorted(s, tails[0] / 2))
    iB = int(np.searchsorted(s, s[-1] - tails[1] / 2))
    return slice(0, max(iA, 1)), slice(iB, len(Q))


def _fill(rng: np.random.Generator, p: KnotParams, rope: RopeConfig) -> KnotParams:
    """Sample every unset field. Always draws the same numbers in the same order."""
    draws = dict(
        handedness="right" if rng.random() < 0.5 else "left",
        loop_size=_uniform(rng, LOOP_SIZE_RANGE),
        lobe_shape=_uniform(rng, LOBE_SHAPE_RANGE),
        cut_frac=_uniform(rng, CUT_FRAC_RANGE),
        stretch=_uniform(rng, STRETCH_RANGE),
        stretch_angle=_uniform(rng, (0, np.pi)),
        noise=_uniform(rng, NOISE_RANGE),
        mirror=bool(rng.random() < 0.5),
        tail_split=_uniform(rng, TAIL_SPLIT_RANGE),
        tail_turns=(_uniform(rng, TAIL_TURN_RANGE), _uniform(rng, TAIL_TURN_RANGE)),
        tail_wiggles=(_uniform(rng, TAIL_WIGGLE_RANGE), _uniform(rng, TAIL_WIGGLE_RANGE)),
        rotation=_uniform(rng, (0, 2 * np.pi)),
    )
    vals = {k: (getattr(p, k) if getattr(p, k) is not None else v) for k, v in draws.items()}
    # Keep the body a reasonable share of the rope (short ropes get smaller knots).
    vals["center"] = p.center
    return KnotParams(**vals)


# --------------------------------------------------------------- public ----
def generate_overhand(seed: int, rope: RopeConfig | None = None, workspace: WorkspaceConfig | None = None,
                      params: KnotParams | None = None) -> GeneratedKnot:
    """A loose overhand knot (trefoil, 3 alternating crossings) lying on the table."""
    rope = rope or RopeConfig()
    ws = workspace or WorkspaceConfig()
    base = params or KnotParams()
    rng = np.random.default_rng([int(seed), 0xC0FFEE])
    spacing = min(0.001, rope.length / (4 * N_POINTS))
    last = None
    for attempt in range(1, MAX_TRIES + 1):
        p = _fill(rng, base, rope)
        noise_rng = np.random.default_rng(rng.integers(2**63))
        try:
            body, centroid = _overhand_body(noise_rng, p, rope, spacing)

            def pattern(n, cids, is_first, sign_first_over, p=p):
                over = [k % 2 == 0 for k in range(n)]  # O U O U O U
                want = 1 if p.handedness == "right" else -1
                signs = []
                for o, c, f in zip(over, cids, is_first):
                    if f:  # earlier strand of crossing c
                        signs.append(sign_first_over[c] if o else -sign_first_over[c])
                if len(set(signs)) != 1:
                    raise _Reject("alternating diagram is not a uniform-sign trefoil")
                if signs[0] != want:
                    over = [not o for o in over]
                return over

            res = _finish(rng, body, rope, ws, p, pattern, 3, spacing)
            tails_idx = _tail_slices(res["Q"], res["tails"])
            Q, cpts, center, reach = _place(rng, res["Q"], res["cpts"], centroid, ws, p, tails_idx)
        except _Reject as e:
            last = e
            continue
        p = replace(p, center=(float(center[0]), float(center[1])))
        return GeneratedKnot(
            centerline=Q, seed=int(seed), kind="overhand", is_knot=True, expected_crossings=3,
            handedness=p.handedness, loop_size=float(p.loop_size), body_length=res["body3d"],
            tail_lengths=res["tails"], center=p.center, rotation=float(p.rotation), noise=float(p.noise),
            params=p, pass_pattern=res["over"], crossing_points=cpts, tails_reachable=reach,
            attempts=attempt, min_clearance=float(res["gap"]),
        )
    raise RuntimeError(f"generate_overhand(seed={seed}) failed after {MAX_TRIES} tries: {last}")


def _overhand_body(rng: np.random.Generator, p: KnotParams, rope: RopeConfig, spacing: float):
    a = p.lobe_shape
    tc = _trefoil_crossing_params(a)
    # Crossings bounding the lobe at t = pi.
    below = tc[tc < np.pi].max()
    above = tc[tc > np.pi].min()
    delta = p.cut_frac * min(np.pi - below, above - np.pi)
    t = np.linspace(np.pi + delta, 3 * np.pi - delta, 4000)
    xy = np.c_[np.sin(t) + a * np.sin(2 * t), np.cos(t) - a * np.cos(2 * t)]
    if p.mirror:
        xy[:, 0] *= -1
    # Affine stretch along a random axis.
    c, s = np.cos(p.stretch_angle), np.sin(p.stretch_angle)
    R = np.array([[c, -s], [s, c]])
    xy = xy @ R @ np.diag([p.stretch, 1.0 / np.sqrt(p.stretch)]) @ R.T
    xy *= 1.0 / _diameter(xy)
    u = (t - t[0]) / (t[-1] - t[0])
    xy = xy + _smooth_noise(rng, u, p.noise)
    xy *= p.loop_size / _diameter(xy)
    if arc_length(xy)[-1] > MAX_BODY_FRACTION * rope.length:
        raise _Reject("knot body too long for the rope")
    xy = _resample_xy(xy, spacing)
    return xy, xy.mean(axis=0)


def generate_unknotted_loop(seed: int, rope: RopeConfig | None = None,
                            workspace: WorkspaceConfig | None = None,
                            kind: str | None = None) -> GeneratedKnot:
    """A rope that crosses itself but is NOT knotted.

    kind "loop": a single curl (1 crossing). kind "fake_overhand": the overhand
    shape with one crossing switched (3 crossings, non-alternating), which is
    the unknot. If kind is None it is chosen from the seed.
    """
    rope = rope or RopeConfig()
    ws = workspace or WorkspaceConfig()
    rng = np.random.default_rng([int(seed), 0x100F])
    if kind is None:
        kind = "loop" if rng.random() < 0.5 else "fake_overhand"
    if kind not in ("loop", "fake_overhand"):
        raise ValueError(f"unknown kind {kind!r}")
    spacing = min(0.001, rope.length / (4 * N_POINTS))
    last = None
    for attempt in range(1, MAX_TRIES + 1):
        p = _fill(rng, KnotParams(), rope)
        noise_rng = np.random.default_rng(rng.integers(2**63))
        switch = int(rng.integers(3))
        try:
            if kind == "loop":
                body, centroid = _curl_body(noise_rng, p, spacing)
                expected = 1

                def pattern(n, cids, is_first, sfo):
                    return [True, False] if p.handedness == "right" else [False, True]
            else:
                body, centroid = _overhand_body(noise_rng, p, rope, spacing)
                expected = 3

                def pattern(n, cids, is_first, sfo, switch=switch):
                    over = [k % 2 == 0 for k in range(n)]
                    flip = cids[2 * switch] if 2 * switch < n else cids[0]
                    return [(not o) if c == flip else o for o, c in zip(over, cids)]

            res = _finish(rng, body, rope, ws, p, pattern, expected, spacing)
            tails_idx = _tail_slices(res["Q"], res["tails"])
            Q, cpts, center, reach = _place(rng, res["Q"], res["cpts"], centroid, ws, p, tails_idx)
        except _Reject as e:
            last = e
            continue
        p = replace(p, center=(float(center[0]), float(center[1])))
        return GeneratedKnot(
            centerline=Q, seed=int(seed), kind=kind, is_knot=False, expected_crossings=expected,
            handedness=None, loop_size=float(p.loop_size), body_length=res["body3d"],
            tail_lengths=res["tails"], center=p.center, rotation=float(p.rotation), noise=float(p.noise),
            params=p, pass_pattern=res["over"], crossing_points=cpts, tails_reachable=reach,
            attempts=attempt, min_clearance=float(res["gap"]),
        )
    raise RuntimeError(f"generate_unknotted_loop(seed={seed}) failed after {MAX_TRIES} tries: {last}")


def _curl_body(rng: np.random.Generator, p: KnotParams, spacing: float):
    """One curl: prolate cycloid x = t - lam sin t, y = -lam cos t around t = 0."""
    lam = 1.6 + 1.4 * (p.lobe_shape - LOBE_SHAPE_RANGE[0]) / (LOBE_SHAPE_RANGE[1] - LOBE_SHAPE_RANGE[0])
    T = np.pi * (0.75 + 0.2 * p.cut_frac)
    t = np.linspace(-T, T, 3000)
    xy = np.c_[t - lam * np.sin(t), -lam * np.cos(t)]
    if p.mirror:
        xy[:, 0] *= -1
    xy *= 1.0 / _diameter(xy)
    u = (t + T) / (2 * T)
    xy = xy + _smooth_noise(rng, u, p.noise)
    xy *= p.loop_size / _diameter(xy)
    xy = _resample_xy(xy, spacing)
    return xy, xy.mean(axis=0)


# ------------------------------------------------------------- debugging ----
def plot_knot(gk: GeneratedKnot, path=None, ax=None, workspace: WorkspaceConfig | None = None):
    """Top view; strands drawn in z order so over strands lie on top."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 4.5))
    P = gk.centerline
    segs = np.stack([P[:-1, :2], P[1:, :2]], axis=1)
    zc = 0.5 * (P[:-1, 2] + P[1:, 2])
    order = np.argsort(zc, kind="stable")
    cmap = matplotlib.colormaps["viridis"]
    colors = cmap(np.linspace(0, 1, len(segs)))
    lw = 7
    # Draw in two layers (low, high) with a white casing so crossings read clearly.
    lowmask = zc[order] < (P[:, 2].min() + 1e-4)
    for mask in (lowmask, ~lowmask):
        idx = order[mask]
        ax.add_collection(LineCollection(segs[idx], colors="white", linewidths=lw + 4, capstyle="round"))
        ax.add_collection(LineCollection(segs[idx], colors=colors[idx], linewidths=lw, capstyle="round"))
    ax.plot(*P[0, :2], "o", color="k", ms=4)
    ax.text(*P[0, :2], " A", fontsize=8)
    ax.text(*P[-1, :2], " B", fontsize=8)
    ws = workspace or WorkspaceConfig()
    (xlo, xhi), (ylo, yhi) = ws.table_bounds
    ax.plot([xlo, xhi, xhi, xlo, xlo], [ylo, ylo, yhi, yhi, ylo], "k--", lw=0.8)
    ax.set_xlim(xlo - 0.02, xhi + 0.02)
    ax.set_ylim(ylo - 0.02, yhi + 0.02)
    ax.set_aspect("equal")
    hand = gk.handedness or "-"
    ax.set_title(f"seed {gk.seed} {gk.kind} {hand} loop {gk.loop_size*100:.1f} cm", fontsize=9)
    if own:
        fig.tight_layout()
        if path is not None:
            fig.savefig(path, dpi=110)
        plt.close(fig)
    return ax
