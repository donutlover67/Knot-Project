"""What the clump-pulling method needs from the camera, without tracing the rope.

From one RGB-D frame:
  * the rope surface as 3D points (x, y, height of the rope top),
  * crossing spots: connected regions where rope lies on rope (rope top higher
    than `stack_height` rope diameters above the table),
  * the rope's free ends: end points of the rope's skeleton.

A knot cannot be drawn with fewer than 3 crossings, so seeing at most 2
crossing spots means the rope might be untied. That is confirmed physically by
pulling the two ends apart (`knotbot.control.end_pull`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    valid: bool = True
    notes: str = ""

    @property
    def n_crossings(self) -> int:
        return len(self.crossing_spots)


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
        return ClumpView(points=np.zeros((0, 3)), valid=False, notes="no rope in view")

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
    return ClumpView(points=points, crossing_spots=spots, ends=ends)
