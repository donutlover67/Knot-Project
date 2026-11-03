"""Simple initial rope centerlines for tests and demos (not knots)."""

from __future__ import annotations

import numpy as np

from knotbot.config import Config


def straight(cfg: Config, center=(0.0, 0.0), angle: float = 0.0, n: int = 200) -> np.ndarray:
    """Straight rope lying on the table, centered at `center`, along direction `angle` (rad)."""
    L, r = cfg.rope.length, cfg.rope.radius
    s = np.linspace(-L / 2, L / 2, n)
    d = np.array([np.cos(angle), np.sin(angle)])
    xy = np.asarray(center, dtype=float) + s[:, None] * d
    return np.c_[xy, np.full(n, r)]


def crossing_loop(cfg: Config, n: int = 400, x0: float = -0.25, turn_radius: float = 0.05,
                  bump_sigma: float = 0.012) -> tuple[np.ndarray, dict]:
    """Rope with exactly one crossing: strand A runs along +x on y=0, U-turns
    (semicircle, counter-clockwise), then strand B runs diagonally down-left
    and crosses OVER strand A, ending on the far side.

    Returns (centerline (n,3), info) where info has the crossing xy, the arc
    length ranges of strands A and B, and the over strand ("B").
    """
    L, r, D = cfg.rope.length, cfg.rope.radius, cfg.rope.diameter
    xa = 0.1
    la = xa - x0
    arc = np.pi * turn_radius
    lb = L - la - arc
    if lb <= 0.15:
        raise ValueError("rope too short for this shape")
    s = np.linspace(0.0, L, n)
    pts = np.zeros((n, 3))
    cy = turn_radius
    d_b = np.array([-1.0, -1.0]) / np.sqrt(2)
    b0 = np.array([xa, 2 * turn_radius])
    for i, si in enumerate(s):
        if si <= la:
            pts[i, :2] = [x0 + si, 0.0]
        elif si <= la + arc:
            th = -np.pi / 2 + (si - la) / turn_radius
            pts[i, :2] = [xa + turn_radius * np.cos(th), cy + turn_radius * np.sin(th)]
        else:
            pts[i, :2] = b0 + d_b * (si - la - arc)
    # Crossing of strand B with y = 0.
    t_cross = b0[1] / -d_b[1]
    cross_xy = b0 + d_b * t_cross
    sB_cross = la + arc + t_cross
    pts[:, 2] = r
    on_b = s > la + arc
    pts[on_b, 2] += 1.05 * D * np.exp(-0.5 * ((s[on_b] - sB_cross) / bump_sigma) ** 2)
    info = dict(cross_xy=cross_xy, A=(0.0, la), B=(la + arc, L), sB_cross=sB_cross,
                sA_cross=cross_xy[0] - x0, over="B")
    return pts, info
