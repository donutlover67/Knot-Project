"""Make tight, ball-like overhand knots the way a person does: tie it loosely, pull the
two tails until the knot jams at a set tension, let go, and lay the rope on the table.

Done physically in the PBD rope simulator, so the result is a real settled state:
the knot shape comes from the rope physics, not from a drawing.

Steps for one knot (`tight_overhand`):
1. Generate a loose overhand (`generator.generate_overhand`) and let it settle.
2. Grip both ends and pull each one outward along its own tail (the direction a
   person pulls to snug a knot) until either end reaches `force` newtons.
3. Hold briefly, lower the ends to the table, release, settle.
4. Lay out the tails: drag each end a random amount back toward the knot along a
   curved path, so the tails lie in natural curves rather than straight lines,
   and the whole rope fits on the table.
5. Rotate and shift the whole rope (a rigid move of a settled rope is still a
   settled rope) so it lies inside the table area with a margin.

The tightness setting is the tail tension in step 2. A repeatable real-world
equivalent: tie the knot, then pull the tails apart with a luggage scale to the
same force.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from knotbot.config import Config
from knotbot.knots.generator import generate_overhand
from knotbot.topology.check import knot_report


@dataclass
class TightKnot:
    centerline: np.ndarray  # settled rope, ordered end A -> end B
    seed: int
    tighten_force: float  # N reached on the tails
    core_length: float  # m of rope used by the knot after tightening
    attempts: int


def _drive(sim, arm_goals: dict, speed: float, stop_force: float | None = None) -> float:
    """Move held ends toward goals (one control period at a time). Returns the peak end force."""
    period = sim.cfg.control.control_period
    n_sub = max(1, int(round(period / sim.timestep)))
    peak = 0.0
    pos = {a: sim.gripper_mocap_position(a) for a in arm_goals}
    for _ in range(100000):
        done = True
        for a, goal in arm_goals.items():
            d = goal - pos[a]
            dist = float(np.linalg.norm(d))
            if dist > 1e-9:
                done = False
                pos[a] = goal if dist <= speed * period else pos[a] + d * (speed * period / dist)
                sim.set_gripper_mocap(a, pos[a].copy())
        for _ in range(n_sub):
            sim.step(1)
        f = max(float(np.linalg.norm(sim.weld_force(a))) for a in arm_goals)
        peak = max(peak, f)
        if stop_force is not None and f >= stop_force:
            break
        if done:
            break
    return peak


def _tail_direction(c: np.ndarray, end: int, back: float = 0.08) -> np.ndarray:
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    k = int(np.argmin(np.abs(s - (back if end == 0 else s[-1] - back))))
    d = c[end, :2] - c[k, :2]
    return d / np.linalg.norm(d)


def _fit_on_table(c: np.ndarray, cfg: Config, rng: np.random.Generator, margin: float = 0.03):
    """Random rotation about z plus a shift that puts the rope inside the table area, or None."""
    (x0, x1), (y0, y1) = cfg.workspace.table_bounds
    center = c[:, :2].mean(axis=0)
    for _ in range(200):
        th = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        xy = (c[:, :2] - center) @ R.T
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        room_x = (x1 - x0 - 2 * margin) - (hi[0] - lo[0])
        room_y = (y1 - y0 - 2 * margin) - (hi[1] - lo[1])
        if room_x < 0 or room_y < 0:
            continue
        sx = x0 + margin - lo[0] + rng.uniform(0, room_x)
        sy = y0 + margin - lo[1] + rng.uniform(0, room_y)
        out = c.copy()
        out[:, :2] = xy + np.array([sx, sy])
        return out
    return None


def tight_overhand(seed: int, config: Config | None = None, force: float = 10.0, speed: float = 0.02,
                   max_attempts: int = 5) -> TightKnot:
    """A settled tight overhand knot, deterministic in `seed`."""
    from knotbot.sim.pbd_simulator import PBDRopeSim

    cfg = config or Config()
    rng = np.random.default_rng([seed, 7])
    r = cfg.rope.radius
    for attempt in range(1, max_attempts + 1):
        gk = generate_overhand(seed * 1000 + attempt - 1 if attempt > 1 else seed, cfg.rope, cfg.workspace)
        sim = PBDRopeSim(cfg, gk.centerline, seed=seed)
        sim.settle(1.0)
        c = sim.rope_centerline()
        n = len(c)
        # 1-2. pull both tails outward along themselves until the knot jams at `force`
        sim.attach(0, 0, 0.0)
        sim.attach(1, n - 2, 1.0)
        da, db = _tail_direction(c, 0), _tail_direction(c, -1)
        a = np.r_[sim.gripper_mocap_position(0)[:2], r + 0.015]
        b = np.r_[sim.gripper_mocap_position(1)[:2], r + 0.015]
        _drive(sim, {0: a, 1: b}, 0.03)  # lift the ends a little first
        far = 0.6
        reached = _drive(sim, {0: np.r_[a[:2] + da * far, a[2]], 1: np.r_[b[:2] + db * far, b[2]]}, speed,
                         stop_force=force)
        if reached < force:
            continue  # the ends ran out of travel before the knot jammed
        # 3. ease off first (moving the held ends back toward the knot removes the tension), then
        #    put the ends down and release. Lowering while the rope is still taut would crush the knot.
        pa, pb = sim.gripper_mocap_position(0), sim.gripper_mocap_position(1)
        _drive(sim, {0: np.r_[pa[:2] - da * 0.02, pa[2]], 1: np.r_[pb[:2] - db * 0.02, pb[2]]}, 0.02)
        pa, pb = sim.gripper_mocap_position(0), sim.gripper_mocap_position(1)
        _drive(sim, {0: np.r_[pa[:2], r], 1: np.r_[pb[:2], r]}, 0.02)
        sim.detach(0)
        sim.detach(1)
        sim.settle(0.5)
        c = sim.rope_centerline()
        rep = knot_report(c)
        if not rep.knotted:
            continue
        # 4. lay the tails out in curves: drag each end part of the way back toward the knot,
        #    swinging sideways, so the rope is not a straight line
        core = rep.core_interval
        knot_xy = c[int(np.searchsorted(np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))],
                                        0.5 * (core[0] + core[1]))), :2]
        for arm, end in ((0, 0), (1, n - 1)):
            sim.attach(arm, end if end == 0 else end - 1, 0.0 if end == 0 else 1.0)
            e = sim.gripper_mocap_position(arm)
            out = e[:2] - knot_xy
            dist = float(np.linalg.norm(out))
            ang = rng.uniform(0.5, 1.2) * rng.choice([-1.0, 1.0])
            rad = dist * rng.uniform(0.45, 0.75)
            u = out / max(dist, 1e-9)
            rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            goal = knot_xy + (rot @ u) * rad
            for t in (0.5, 1.0):  # two legs, so the end sweeps an arc
                mid = e[:2] + t * (goal - e[:2])
                mid = knot_xy + (mid - knot_xy) * (rad + (dist - rad) * (1 - t)) / max(np.linalg.norm(mid - knot_xy), 1e-9)
                _drive(sim, {arm: np.r_[mid, r + 0.01]}, 0.05)
            _drive(sim, {arm: np.r_[sim.gripper_mocap_position(arm)[:2], r]}, 0.02)
            sim.detach(arm)
            sim.settle(0.3)
        c = sim.rope_centerline()
        rep = knot_report(c)
        if not rep.knotted:
            continue
        # 5. place it on the table
        placed = _fit_on_table(c, cfg, rng)
        if placed is None:
            continue
        sim.close()
        return TightKnot(centerline=placed, seed=seed, tighten_force=float(reached),
                         core_length=float(rep.knot_core_length), attempts=attempt)
    raise RuntimeError(f"could not make a tight knot for seed {seed} in {max_attempts} attempts")
