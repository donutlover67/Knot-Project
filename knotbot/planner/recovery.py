"""Recovery move for when perception cannot trace the rope.

Mid-episode, strands often end up stacked or lying side by side, so the camera
can no longer trace the rope. A static scene gives the same result on every
recapture, so the robot changes the scene instead. It grasps the highest point
of the rope (the top strand of the stack), lifts it, shifts it a few centimeters
sideways, and puts it down. Then it looks again.

This only needs the rope's mask and heights (`Perception.rough_rope_points`),
not a traced centerline. The move is a normal Move, so the controller's force
rule applies to it like any other pull.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from knotbot.config import Config, arm_can_reach
from knotbot.core.types import GraspSpec, Move


def recovery_move(points: np.ndarray, config: Config, attempt: int = 0,
                  shift: float = 0.03, lift: float = 0.04) -> Optional[Move]:
    """Lift-and-shift the top strand. `points` = (N, 3) world xy + rope-top height."""
    if points is None or len(points) < 10:
        return None
    D = config.rope.diameter
    xy, h = points[:, :2], points[:, 2]
    top = int(np.argmax(h))
    near = (np.linalg.norm(xy - xy[top], axis=1) < 0.01) & (h > h[top] - 0.003)
    grasp = xy[near].mean(axis=0)
    stacked = h > 1.5 * D
    center = xy[stacked].mean(axis=0) if stacked.sum() >= 5 else xy.mean(axis=0)
    d = grasp - center
    if np.linalg.norm(d) < 1e-3:
        d = grasp - xy.mean(axis=0)
    if np.linalg.norm(d) < 1e-3:
        d = np.array([1.0, 0.0])
    d = d / np.linalg.norm(d)
    ang = (np.pi / 2) * attempt  # try a different direction on each consecutive attempt
    c, s = np.cos(ang), np.sin(ang)
    d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
    ws = config.workspace
    (x0, x1), (y0, y1) = ws.table_bounds
    for arm in sorted((0, 1), key=lambda a: np.linalg.norm(grasp - np.asarray(ws.arm_bases[a]))):
        for sign in (1.0, -1.0):
            dd = d * sign
            end = grasp + dd * shift
            if not (x0 <= end[0] <= x1 and y0 <= end[1] <= y1):
                continue
            if arm_can_reach(ws, arm, grasp) and arm_can_reach(ws, arm, end):
                return Move(pull=GraspSpec(xy=grasp, s=0.0, arm=arm), direction=dd, distance=shift,
                            lift=min(lift, ws.max_lift), anchor=None, speed=config.control.pull_speed,
                            label=f"recover:lift_shift:{attempt}")
    return None
