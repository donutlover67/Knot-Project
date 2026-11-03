"""Physical cross-check of the knot test: grab both rope ends and pull them apart.

A rope with no knot can be pulled nearly straight, so its projection ends up with
zero crossings. A knotted rope cannot: the knot tightens and stays. This check
uses the simulator directly (the robot does not do this), so it can only
verify the topological knot check in simulation. It does not model a real arm.
"""

from __future__ import annotations

import numpy as np

from knotbot.topology.check import knot_report


def pull_apart(sim, target_fraction: float = 0.97, lift: float = 0.03, duration: float = 6.0,
               max_force: float = 15.0) -> dict:
    """Pull the two ends apart until they are `target_fraction` * length apart or tension stalls.

    Returns the knot report and crossing count of the stretched rope.
    """
    cfg = sim.cfg
    L = cfg.rope.length
    c = sim.rope_centerline()
    n = len(c) - 1
    for arm in (0, 1):
        sim.detach(arm)
    sim.attach(0, 0, 0.0)
    sim.attach(1, n - 1, 1.0)
    a0 = sim.gripper_mocap_position(0).copy()
    b0 = sim.gripper_mocap_position(1).copy()
    mid = 0.5 * (a0[:2] + b0[:2])
    d = b0[:2] - a0[:2]
    d = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-6 else np.array([1.0, 0.0])
    half = 0.5 * target_fraction * L
    a1 = np.r_[mid - d * half, cfg.rope.radius + lift]
    b1 = np.r_[mid + d * half, cfg.rope.radius + lift]
    steps = int(duration / sim.timestep)
    stalled = False
    u = 0.0
    du = 1.0 / steps
    for _ in range(steps):
        if max(np.linalg.norm(sim.weld_force(0)), np.linalg.norm(sim.weld_force(1))) > max_force:
            stalled = True
        else:
            u = min(1.0, u + du)
        sim.set_gripper_mocap(0, (1 - u) * a0 + u * a1)
        sim.set_gripper_mocap(1, (1 - u) * b0 + u * b1)
        sim.step(1)
        if not sim.is_stable():
            break
    c = sim.rope_centerline()
    r = knot_report(c)
    return {
        "end_separation": float(np.linalg.norm(c[-1, :2] - c[0, :2])),
        "crossings": int(r.n_crossings_raw),
        "knotted_over": bool(r.knotted),
        "knotted_under": tuple(r.alexander_under) != (1,),
        "stalled": stalled,
        "stable": bool(sim.is_stable()),
        "straight": int(r.n_crossings_raw) == 0,
    }
