"""Position-based-dynamics (PBD) rope physics: tight knots without self-pass-through.

Why not MuJoCo for the rope: MuJoCo scales constraint stiffness by body mass, and
a 10 mm cotton rope split into segments has gram-weight bodies. In a tightening
knot the contacts then yield below ~1 N and strands pass through each other
(measured; see docs/design.md section 3). Making bodies heavier holds the knot
but corrupts the load-cell forces. This solver instead enforces the constraints
geometrically:

* the rope is N particles about one diameter apart;
* inextensibility is solved exactly for the whole chain every iteration
  (tridiagonal Newton step), so the rope cannot stretch;
* every pair of non-neighbouring segments is kept at least one diameter apart
  (capsule-capsule projection) with rope-rope Coulomb friction;
* the table is a z >= radius constraint with Coulomb friction;
* a gripper holds a particle through a stiff spring (rope squashing in the jaws,
  arm flexing) and the rope stretches slightly (axial stiffness EA), so tension
  builds over several control periods instead of jumping, as on real hardware;
  the force on a gripper is that spring's force.

Substeps are small (relative motion per substep is far below the diameter), so
strands cannot jump through each other between checks. Validated in
tests/test_pbd.py: drag force equals mu*m*g, a tight overhand pulled to 20 N
stays knotted, and the rope does not drift after release.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _cp(ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz):
    """Closest-point parameters (s, t) between segments a-b and c-d (scalar form)."""
    d1x, d1y, d1z = bx - ax, by - ay, bz - az
    d2x, d2y, d2z = dx - cx, dy - cy, dz - cz
    rx, ry, rz = ax - cx, ay - cy, az - cz
    a = d1x * d1x + d1y * d1y + d1z * d1z
    e = d2x * d2x + d2y * d2y + d2z * d2z
    f = d2x * rx + d2y * ry + d2z * rz
    if a <= 1e-14 and e <= 1e-14:
        return 0.0, 0.0
    if a <= 1e-14:
        return 0.0, min(max(f / e, 0.0), 1.0)
    c = d1x * rx + d1y * ry + d1z * rz
    if e <= 1e-14:
        return min(max(-c / a, 0.0), 1.0), 0.0
    b = d1x * d2x + d1y * d2y + d1z * d2z
    den = a * e - b * b
    s = 0.0
    if den > 1e-14:
        s = min(max((b * f - c * e) / den, 0.0), 1.0)
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = min(max(-c / a, 0.0), 1.0)
    elif t > 1.0:
        t = 1.0
        s = min(max((b - c) / a, 0.0), 1.0)
    return s, t


@njit(cache=True)
def closest_params(p1, q1, p2, q2):
    """Parameters (s, t) of the closest points between segments p1-q1 and p2-q2."""
    return _cp(p1[0], p1[1], p1[2], q1[0], q1[1], q1[2], p2[0], p2[1], p2[2], q2[0], q2[1], q2[2])


@njit(cache=True)
def min_gap(x, min_index_gap):
    """Smallest axis-to-axis distance between segments at least `min_index_gap` apart in index."""
    n = x.shape[0]
    best = 1e9
    for i in range(n - 1):
        for j in range(i + min_index_gap, n - 1):
            s, t = _cp(x[i, 0], x[i, 1], x[i, 2], x[i + 1, 0], x[i + 1, 1], x[i + 1, 2],
                       x[j, 0], x[j, 1], x[j, 2], x[j + 1, 0], x[j + 1, 1], x[j + 1, 2])
            ex = x[i, 0] + s * (x[i + 1, 0] - x[i, 0]) - x[j, 0] - t * (x[j + 1, 0] - x[j, 0])
            ey = x[i, 1] + s * (x[i + 1, 1] - x[i, 1]) - x[j, 1] - t * (x[j + 1, 1] - x[j, 1])
            ez = x[i, 2] + s * (x[i + 1, 2] - x[i, 2]) - x[j, 2] - t * (x[j + 1, 2] - x[j, 2])
            dd = np.sqrt(ex * ex + ey * ey + ez * ez)
            if dd < best:
                best = dd
    return best


@njit(cache=True)
def broadphase(x, reach):
    """Candidate segment pairs (j >= i + 3) whose midpoints are within `reach`."""
    n = x.shape[0]
    cap = n * 64
    ci = np.empty(cap, np.int64)
    cj = np.empty(cap, np.int64)
    nc = 0
    r2 = reach * reach
    for i in range(n - 1):
        mx = 0.5 * (x[i, 0] + x[i + 1, 0])
        my = 0.5 * (x[i, 1] + x[i + 1, 1])
        mz = 0.5 * (x[i, 2] + x[i + 1, 2])
        for j in range(i + 3, n - 1):
            ex = mx - 0.5 * (x[j, 0] + x[j + 1, 0])
            ey = my - 0.5 * (x[j, 1] + x[j + 1, 1])
            ez = mz - 0.5 * (x[j, 2] + x[j + 1, 2])
            if ex * ex + ey * ey + ez * ez < r2 and nc < cap:
                ci[nc] = i
                cj[nc] = j
                nc += 1
    return ci[:nc], cj[:nc]


@njit(cache=True)
def _chain_project(p, w, l0, newton, pins, force, h, nrm, C, a, b, c, lam, cp, dp, alpha_t, lam_tot):
    n = p.shape[0]
    m = n - 1
    ih2 = 1.0 / (h * h)
    for _ in range(newton):
        for k in range(m):
            ex = p[k + 1, 0] - p[k, 0]
            ey = p[k + 1, 1] - p[k, 1]
            ez = p[k + 1, 2] - p[k, 2]
            L = np.sqrt(ex * ex + ey * ey + ez * ez)
            il = 1.0 / max(L, 1e-12)
            nrm[k, 0] = ex * il
            nrm[k, 1] = ey * il
            nrm[k, 2] = ez * il
            C[k] = L - l0
        for k in range(m):
            # XPBD compliance of one link (alpha_t = link compliance / h^2): the rope stretches a
            # little under tension, as cotton does, and the system stays solvable when pulled straight
            b[k] = w[k] + w[k + 1] + alpha_t
            if k > 0:
                a[k] = -w[k] * (nrm[k, 0] * nrm[k - 1, 0] + nrm[k, 1] * nrm[k - 1, 1] + nrm[k, 2] * nrm[k - 1, 2])
            else:
                a[k] = 0.0
            if k < m - 1:
                c[k] = -w[k + 1] * (nrm[k, 0] * nrm[k + 1, 0] + nrm[k, 1] * nrm[k + 1, 1] + nrm[k, 2] * nrm[k + 1, 2])
            else:
                c[k] = 0.0
            if w[k] + w[k + 1] == 0.0:  # both ends of the link pinned
                b[k] = 1.0
                a[k] = 0.0
                c[k] = 0.0
                C[k] = 0.0
        cp[0] = c[0] / b[0]
        dp[0] = (-C[0] - alpha_t * lam_tot[0]) / b[0]
        for k in range(1, m):
            den = b[k] - a[k] * cp[k - 1]
            cp[k] = c[k] / den
            dp[k] = (-C[k] - alpha_t * lam_tot[k] - a[k] * dp[k - 1]) / den
        lam[m - 1] = dp[m - 1]
        for k in range(m - 2, -1, -1):
            lam[k] = dp[k] - cp[k] * lam[k + 1]
        for k in range(m):
            lam_tot[k] += lam[k]
        for i in range(n):
            ix = 0.0
            iy = 0.0
            iz = 0.0
            if i > 0:
                ix += lam[i - 1] * nrm[i - 1, 0]
                iy += lam[i - 1] * nrm[i - 1, 1]
                iz += lam[i - 1] * nrm[i - 1, 2]
            if i < m:
                ix -= lam[i] * nrm[i, 0]
                iy -= lam[i] * nrm[i, 1]
                iz -= lam[i] * nrm[i, 2]
            if w[i] > 0:
                p[i, 0] += w[i] * ix
                p[i, 1] += w[i] * iy
                p[i, 2] += w[i] * iz
            else:
                for aa in range(2):  # the rope pulls the pinned particle along the impulse
                    if pins[aa] == i:
                        force[aa, 0] += ix * ih2
                        force[aa, 1] += iy * ih2
                        force[aa, 2] += iz * ih2


@njit(cache=True)
def substep(x, v, w, pins, pin_pos, ci, cj, h, iters, l0, r, g, mu_table, mu_rope, k_bend, damping,
            link_compliance, grip_compliance):
    """Advance one substep in place. Returns the force (2, 3) the rope exerts on each gripper.

    A gripper holds its particle through a stiff spring (compliance `grip_compliance`, m/N),
    standing in for the rope squashing in the jaws and the arm flexing. Links stretch with
    compliance `link_compliance` (m/N per link)."""
    n = x.shape[0]
    m = n - 1
    D = 2.0 * r
    x0 = x.copy()
    p = np.empty_like(x)
    keep = 1.0 - damping * h
    for i in range(n):
        if w[i] > 0:
            v[i, 2] -= g * h
            v[i, 0] *= keep
            v[i, 1] *= keep
            v[i, 2] *= keep
        p[i, 0] = x[i, 0] + h * v[i, 0]
        p[i, 1] = x[i, 1] + h * v[i, 1]
        p[i, 2] = x[i, 2] + h * v[i, 2]
    force = np.zeros((2, 3))
    lam_tot = np.zeros(m)
    lam_grip = np.zeros((2, 3))
    alpha_link = link_compliance / (h * h)
    alpha_grip = grip_compliance / (h * h)
    nrm = np.empty((m, 3))
    Cb = np.empty(m)
    ab = np.empty(m)
    bb = np.empty(m)
    cb_ = np.empty(m)
    lamb = np.empty(m)
    cpb = np.empty(m)
    dpb = np.empty(m)
    nc = ci.shape[0]
    for it in range(iters):
        if k_bend > 0:  # weak bending: resist folding of i, i+1, i+2
            for i in range(n - 2):
                ex = p[i + 2, 0] - p[i, 0]
                ey = p[i + 2, 1] - p[i, 1]
                ez = p[i + 2, 2] - p[i, 2]
                L = np.sqrt(ex * ex + ey * ey + ez * ez)
                ws = w[i] + w[i + 2]
                if L < 1e-12 or ws == 0.0:
                    continue
                corr = k_bend * (L - 2.0 * l0) / ws
                if corr > 0:
                    continue
                f_ = corr / L
                p[i, 0] += w[i] * f_ * ex
                p[i, 1] += w[i] * f_ * ey
                p[i, 2] += w[i] * f_ * ez
                p[i + 2, 0] -= w[i + 2] * f_ * ex
                p[i + 2, 1] -= w[i + 2] * f_ * ey
                p[i + 2, 2] -= w[i + 2] * f_ * ez
        # Exact inextensibility first, contacts last: under high tension the chain solve must not
        # get the final word, or it pushes strands back into each other inside a jammed knot.
        _chain_project(p, w, l0, 2, pins, force, h, nrm, Cb, ab, bb, cb_, lamb, cpb, dpb, alpha_link, lam_tot)
        for aa in range(2):  # grippers: compliant attachment of a particle to its target (XPBD)
            i = pins[aa]
            if i < 0:
                continue
            for k in range(3):
                Ck = p[i, k] - pin_pos[aa, k]
                dl = (-Ck - alpha_grip * lam_grip[aa, k]) / (w[i] + alpha_grip)
                p[i, k] += w[i] * dl
                lam_grip[aa, k] += dl
        for cc in range(nc):  # rope-rope contact with friction
            i = ci[cc]
            j = cj[cc]
            s, t = _cp(p[i, 0], p[i, 1], p[i, 2], p[i + 1, 0], p[i + 1, 1], p[i + 1, 2],
                       p[j, 0], p[j, 1], p[j, 2], p[j + 1, 0], p[j + 1, 1], p[j + 1, 2])
            cax = p[i, 0] + s * (p[i + 1, 0] - p[i, 0])
            cay = p[i, 1] + s * (p[i + 1, 1] - p[i, 1])
            caz = p[i, 2] + s * (p[i + 1, 2] - p[i, 2])
            cbx = p[j, 0] + t * (p[j + 1, 0] - p[j, 0])
            cby = p[j, 1] + t * (p[j + 1, 1] - p[j, 1])
            cbz = p[j, 2] + t * (p[j + 1, 2] - p[j, 2])
            ex, ey, ez = cax - cbx, cay - cby, caz - cbz
            dist = np.sqrt(ex * ex + ey * ey + ez * ez)
            if dist >= D or dist < 1e-12:
                continue
            nx, ny, nz = ex / dist, ey / dist, ez / dist
            wa0 = (1 - s) * w[i]
            wa1 = s * w[i + 1]
            wb0 = (1 - t) * w[j]
            wb1 = t * w[j + 1]
            wsum = (1 - s) * wa0 + s * wa1 + (1 - t) * wb0 + t * wb1
            if wsum <= 0:
                continue
            pen = D - dist
            lam = pen / wsum
            # relative tangential motion of the two contact points during this substep
            rx = (cax - (x0[i, 0] + s * (x0[i + 1, 0] - x0[i, 0]))) - (cbx - (x0[j, 0] + t * (x0[j + 1, 0] - x0[j, 0])))
            ry = (cay - (x0[i, 1] + s * (x0[i + 1, 1] - x0[i, 1]))) - (cby - (x0[j, 1] + t * (x0[j + 1, 1] - x0[j, 1])))
            rz = (caz - (x0[i, 2] + s * (x0[i + 1, 2] - x0[i, 2]))) - (cbz - (x0[j, 2] + t * (x0[j + 1, 2] - x0[j, 2])))
            rn = rx * nx + ry * ny + rz * nz
            tx, ty, tz = rx - rn * nx, ry - rn * ny, rz - rn * nz
            tl = np.sqrt(tx * tx + ty * ty + tz * tz)
            frx = 0.0
            fry = 0.0
            frz = 0.0
            if tl > 1e-12:
                q = (1.0 if tl < mu_rope * pen else mu_rope * pen / tl) / wsum
                frx, fry, frz = tx * q, ty * q, tz * q
            dkx = lam * nx - frx
            dky = lam * ny - fry
            dkz = lam * nz - frz
            p[i, 0] += wa0 * dkx
            p[i, 1] += wa0 * dky
            p[i, 2] += wa0 * dkz
            p[i + 1, 0] += wa1 * dkx
            p[i + 1, 1] += wa1 * dky
            p[i + 1, 2] += wa1 * dkz
            p[j, 0] -= wb0 * dkx
            p[j, 1] -= wb0 * dky
            p[j, 2] -= wb0 * dkz
            p[j + 1, 0] -= wb1 * dkx
            p[j + 1, 1] -= wb1 * dky
            p[j + 1, 2] -= wb1 * dkz
        for i in range(n):  # table contact with friction
            if w[i] == 0.0 or p[i, 2] >= r:
                continue
            dn = r - p[i, 2]
            p[i, 2] = r
            dx = p[i, 0] - x0[i, 0]
            dy = p[i, 1] - x0[i, 1]
            tl = np.sqrt(dx * dx + dy * dy)
            if tl < 1e-12:
                continue
            if tl < mu_table * dn:
                p[i, 0] = x0[i, 0]
                p[i, 1] = x0[i, 1]
            else:
                f_ = mu_table * dn / tl
                p[i, 0] -= dx * f_
                p[i, 1] -= dy * f_
    ih = 1.0 / h
    for i in range(n):
        for k in range(3):
            v[i, k] = (p[i, k] - x[i, k]) * ih
            x[i, k] = p[i, k]
    for aa in range(2):  # reaction on the gripper: the rope pulls it toward the held particle
        if pins[aa] >= 0:
            for k in range(3):
                force[aa, k] = -lam_grip[aa, k] / (h * h)
    return force


class PBDRope:
    """The rope state plus the solver settings. Units SI; z up; table at z = 0."""

    def __init__(self, points: np.ndarray, length: float, radius: float, mass: float, spacing: float,
                 h: float, iters: int, mu_table: float, mu_rope: float, k_bend: float, damping: float,
                 axial_stiffness: float = 2000.0, grip_stiffness: float = 2000.0,
                 g: float = 9.81, broadphase_every: int = 8):
        P = np.asarray(points, float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        n = int(round(length / spacing)) + 1
        u = np.linspace(0, s[-1], n)
        self.x = np.stack([np.interp(u, s, P[:, k]) for k in range(3)], 1)
        self.x[:, 2] = np.maximum(self.x[:, 2], radius)
        self.l0 = s[-1] / (n - 1)
        self.v = np.zeros_like(self.x)
        self.m = mass / n
        self.w = np.full(n, 1.0 / self.m)
        self.pins = np.array([-1, -1], np.int64)
        self.pin_pos = np.zeros((2, 3))
        self.h, self.iters, self.r, self.g = h, iters, radius, g
        self.mu_table, self.mu_rope, self.k_bend, self.damping = mu_table, mu_rope, k_bend, damping
        self.broadphase_every = broadphase_every
        self.link_compliance = self.l0 / axial_stiffness  # m/N per link (EA in N)
        self.grip_compliance = 1.0 / grip_stiffness  # m/N
        self.force = np.zeros((2, 3))
        self._ci = self._cj = None
        self._k = 0

    @property
    def n(self) -> int:
        return len(self.x)

    def pin(self, arm: int, idx: int) -> None:
        """Attach gripper `arm` to particle `idx` (through the compliant grip)."""
        self.pins[arm] = idx
        self.pin_pos[arm] = self.x[idx]

    def unpin(self, arm: int) -> None:
        self.pins[arm] = -1

    def substep(self) -> np.ndarray:
        """One substep with the current pin targets; returns force (2, 3) on each pin."""
        if self._ci is None or self._k % self.broadphase_every == 0:
            # Margin covers how far segments can move before the next broadphase.
            reach = 2 * self.r + 2 * self.l0 + 0.01
            self._ci, self._cj = broadphase(self.x, reach)
        self._k += 1
        f = substep(self.x, self.v, self.w, self.pins, self.pin_pos, self._ci, self._cj, self.h, self.iters,
                    self.l0, self.r, self.g, self.mu_table, self.mu_rope, self.k_bend, self.damping,
                    self.link_compliance, self.grip_compliance)
        self.force = f
        return f
