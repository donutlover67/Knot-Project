"""What the clump-pulling method needs from the camera, without tracing the rope.

From one RGB-D frame:
  * the rope surface as 3D points (x, y, height of the rope top),
  * crossing spots: connected regions where rope lies on rope (rope top higher
    than `stack_height` rope diameters above the table),
  * the rope's free ends: end points of the rope's skeleton.

A crossing spot is a connected region of rope on rope. It is NOT the same as
a crossing: crossings close together merge into one spot (a tight knot can be
a single spot). The planner therefore uses spot count AND spot size to decide
when to try the end-pull test, and always confirms with that physical test.

Grasp poses: `grasp_pose(view, xy)` gives the jaw angle (perpendicular to the
local rope direction, estimated from nearby rope points at the same height)
and the height of the rope centerline there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from knotbot.core.types import SensorFrame
from knotbot.perception.image import CameraPerception, _prune_spurs


@dataclass
class ClumpView:
    points: np.ndarray  # (N, 3): world x, y and rope-top height above the table (m)
    crossing_spots: list = field(default_factory=list)  # [(xy (2,), area_m2)]
    ends: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (k, 2) world xy
    end_yaws: list = field(default_factory=list)  # jaw angle per end (rad) or None
    rope_radius: float = 0.005
    valid: bool = True
    notes: str = ""

    @property
    def n_crossings(self) -> int:
        return len(self.crossing_spots)


def rope_axis(points: np.ndarray, xy: np.ndarray, top_height: float, radius: float = 0.012,
              layer: float = 0.004) -> Optional[float]:
    """Direction (rad) of the rope through `xy`, from rope points within `radius` whose
    top height is within `layer` of `top_height` (same strand layer). None if unclear."""
    if points is None or len(points) < 5:
        return None
    d = np.linalg.norm(points[:, :2] - np.asarray(xy, float)[:2], axis=1)
    sel = points[(d < radius) & (np.abs(points[:, 2] - top_height) < layer), :2]
    if len(sel) < 5:
        return None
    c = sel - sel.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    if w[1] < 2.0 * max(w[0], 1e-12):  # no dominant direction (blob or crossing center)
        return None
    return float(np.arctan2(v[1, 1], v[0, 1]))


def grasp_pose(view: "ClumpView", xy: np.ndarray, top_height: Optional[float] = None) -> tuple:
    """(jaw yaw or None, rope-centerline height) for a grasp at `xy`.

    The jaws close across the rope, i.e. perpendicular to its local direction.
    The centerline height is the measured rope-top height minus one radius,
    never below the radius (rope lying on the table).
    """
    r = view.rope_radius
    if top_height is None:
        d = np.linalg.norm(view.points[:, :2] - np.asarray(xy, float)[:2], axis=1)
        near = view.points[d < 0.004]
        top_height = float(near[:, 2].max()) if len(near) else 2 * r
    axis = rope_axis(view.points, xy, top_height)
    yaw = None if axis is None else float((axis + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi)
    return yaw, max(r, float(top_height) - r)


def _endpoints(skel: np.ndarray) -> np.ndarray:
    nb = ndi.convolve(skel.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    return np.argwhere(skel & (nb == 1))


def clump_view(perception: CameraPerception, frame: SensorFrame, stack_height: float = 1.5,
               min_spot_area_frac: float = 0.5, max_points: int = 4000) -> ClumpView:
    """Summarize the rope for clump pulling. `stack_height` is in rope diameters."""
    D = perception.config.rope.diameter
    mask, height, ok, _plane = perception.rope_mask(frame)
    cam = frame.camera
    sel = mask & ok & np.isfinite(height)
    if sel.sum() < 20:
        return ClumpView(points=np.zeros((0, 3)), valid=False, notes="no rope in view", rope_radius=D / 2)

    depth_table = float(np.nanmedian(np.where(ok & ~mask, frame.depth, np.nan)))
    m_per_px = depth_table / cam.fx  # size of one pixel on the table (m)
    width_px = D / m_per_px

    vv, uu = np.nonzero(sel)
    keep = np.linspace(0, len(vv) - 1, min(max_points, len(vv))).astype(int)
    uv = np.stack([uu[keep], vv[keep]], 1).astype(float)
    P = cam.unproject(uv, frame.depth[vv[keep], uu[keep]].astype(float))
    points = np.c_[P[:, :2], height[vv[keep], uu[keep]]]

    # Crossing spots: rope on rope. Ignore specks smaller than half a rope-width square.
    stacked = sel & (np.nan_to_num(height) > stack_height * D)
    stacked = ndi.binary_opening(stacked, iterations=1)
    lab, n = ndi.label(stacked, structure=np.ones((3, 3)))
    spots = []
    for k in range(1, n + 1):
        pix = np.argwhere(lab == k)
        if len(pix) < min_spot_area_frac * width_px ** 2:
            continue
        c = pix.mean(axis=0)
        xy = cam.unproject(np.array([[c[1], c[0]]]), np.array([depth_table]))[0, :2]
        spots.append((xy, len(pix) * m_per_px ** 2))

    # Free ends: skeleton end points after pruning short spurs.
    skel, _ = _prune_spurs(skeletonize(mask), spur_len=2.0 * width_px)
    ep = _endpoints(skel)
    ends = np.zeros((0, 2))
    if len(ep):
        d = frame.depth[ep[:, 0], ep[:, 1]].astype(float)
        d = np.where(np.isfinite(d) & (d > 0), d, depth_table)
        ends = cam.unproject(ep[:, ::-1].astype(float), d)[:, :2]
    view = ClumpView(points=points, crossing_spots=spots, ends=ends, rope_radius=D / 2)
    view.end_yaws = [grasp_pose(view, e)[0] for e in ends]
    return view
