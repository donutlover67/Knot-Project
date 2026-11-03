import numpy as np
import pytest

from knotbot.config import Config
from knotbot.core.types import CameraModel
from knotbot.sim.shapes import crossing_loop, straight
from knotbot.sim.simulator import RopeSim


def _blue_mask(rgb):
    rgb = rgb.astype(int)
    return (rgb[..., 2] > rgb[..., 0] + 60) & (rgb[..., 2] > rgb[..., 1] + 40)


@pytest.fixture(scope="module")
def loop_sim():
    cfg = Config()
    P, info = crossing_loop(cfg)
    sim = RopeSim(cfg, P)
    sim.settle(0.4)
    rgb, depth = sim.render_rgbd()
    yield cfg, sim, rgb, depth
    sim.close()


def test_camera_model_matches_config(loop_sim):
    cfg, sim, rgb, depth = loop_sim
    c = cfg.camera
    ref = CameraModel.overhead(c.height, c.width_px, c.height_px, c.fovy_deg)
    cm = sim.camera_model()
    for k in ("fx", "fy", "cx", "cy", "width", "height"):
        assert getattr(cm, k) == getattr(ref, k)
    assert np.allclose(cm.R_wc, ref.R_wc) and np.allclose(cm.t_wc, ref.t_wc)
    assert rgb.shape == (c.height_px, c.width_px, 3) and rgb.dtype == np.uint8
    assert depth.shape == (c.height_px, c.width_px) and depth.dtype == np.float32


def test_rope_pixels_and_depth(loop_sim):
    cfg, sim, rgb, depth = loop_sim
    cm = sim.camera_model()
    V = sim.rope_centerline()
    mid = 0.5 * (V[:-1] + V[1:])
    uv, z = cm.project(mid)
    ui = np.round(uv).astype(int)
    mask = _blue_mask(rgb)
    assert mask[ui[:, 1], ui[:, 0]].all()
    # Table is not blue.
    assert mask.mean() < 0.05
    # Depth at rope pixels = distance from camera to the rope top, except where
    # another strand lies above (the crossing).
    n = len(mid)
    occluded = np.zeros(n, bool)
    for i in range(n):
        for j in range(n):
            if abs(i - j) >= 3 and np.linalg.norm(mid[i, :2] - mid[j, :2]) < cfg.rope.diameter \
                    and mid[j, 2] > mid[i, 2] + 1e-3:
                occluded[i] = True
    assert occluded.sum() <= 4
    top = mid[:, 2] + cfg.rope.radius
    err = depth[ui[:, 1], ui[:, 0]] - (cfg.camera.height - top)
    assert np.abs(err[~occluded]).max() < 2e-3
    # Bare table far from the rope.
    assert depth[3, 3] == pytest.approx(cfg.camera.height - 0.0, abs=1e-3)


@pytest.mark.parametrize("angle,axis", [(0.0, "v"), (np.pi / 2, "u")])
def test_subpixel_projection(angle, axis):
    """Mask centroid across a straight rope agrees with the projected centerline to < 0.5 px."""
    cfg = Config()
    sim = RopeSim(cfg, straight(cfg, center=(0.04, -0.07), angle=angle))
    sim.settle(0.1)
    rgb, _ = sim.render_rgbd()
    mask = _blue_mask(rgb)
    cm = sim.camera_model()
    V = sim.rope_centerline()
    uv, _ = cm.project(V[5:-5])
    inside = (uv[:, 0] > 5) & (uv[:, 0] < cm.width - 6) & (uv[:, 1] > 5) & (uv[:, 1] < cm.height - 6)
    uv = uv[inside]
    assert len(uv) > 20
    errs = []
    for (u, v) in uv[::4]:
        if axis == "v":
            col = int(round(u))
            rows = np.nonzero(mask[:, col])[0]
            errs.append(rows.mean() - v)
        else:
            row = int(round(v))
            cols = np.nonzero(mask[row, :])[0]
            errs.append(cols.mean() - u)
    assert np.abs(errs).max() < 0.5
    sim.close()
