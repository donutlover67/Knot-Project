"""Test support for perception: synthetic rope curves and a static RGB-D renderer.

This is the ONLY module in ``knotbot.perception`` that may import MuJoCo, and it
does so lazily inside :func:`render_rope_scene`. Nothing in the perception
pipeline imports this module; it exists so perception can be tested on rendered
images without the dynamic simulator.

Curve helpers return ordered (N, 3) centerlines in the world frame (z = height
of the rope axis above the table; a rope lying on the table has z = r).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from knotbot.config import Config, RopeConfig
from knotbot.core.types import CameraModel, SensorFrame
from knotbot.topology.diagram import arc_length, planar_diagram


# ------------------------------------------------------------------ curves ----
def resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a polyline at (approximately) uniform arc-length spacing."""
    p = np.asarray(points, float)
    s = arc_length(p)
    n = max(int(round(s[-1] / spacing)), 1) + 1
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, p[:, k]) for k in range(p.shape[1])], axis=1)


def _scale_to_length(xy: np.ndarray, length: float) -> np.ndarray:
    L = arc_length(xy)[-1]
    return xy * (length / L)


def _hermite(p0, t0, p1, t1, n):
    s = np.linspace(0, 1, n)[:, None]
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    return h00 * p0 + h10 * t0 + h01 * p1 + h11 * t1


def lift_over_strands(xy: np.ndarray, r: float, pattern: Optional[list[bool]] = None,
                      lift: float = 2.0, sigma: float = 0.012) -> np.ndarray:
    """Give a planar curve heights: z = r, plus a smooth bump of `lift*r` on the
    over strand of every crossing. `pattern` lists over(True)/under(False) for
    the passes ordered along the rope; default alternates starting with over.
    Returns (N, 3)."""
    xy = np.asarray(xy, float)
    flat = np.c_[xy, np.zeros(len(xy))]
    d = planar_diagram(flat)
    s = d.arc_length
    passes = []
    for c in d.crossings:
        passes += [c.over_s, c.under_s]
    passes = sorted(passes)
    if pattern is None:
        pattern = [i % 2 == 0 for i in range(len(passes))]
    z = np.full(len(xy), r)
    for sp, over in zip(passes, pattern):
        if over:
            z += lift * r * np.exp(-0.5 * ((s - sp) / sigma) ** 2)
    return np.c_[xy, z]


def _place(xy: np.ndarray, rng: np.random.Generator, bounds) -> np.ndarray:
    """Random rotation, then a random translation that keeps xy within bounds."""
    th = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = (xy - xy.mean(0)) @ R.T
    lo = np.array([bounds[0][0], bounds[1][0]]) - xy.min(0)
    hi = np.array([bounds[0][1], bounds[1][1]]) - xy.max(0)
    if np.any(hi < lo):
        return None
    return xy + rng.uniform(lo, hi)


def _smooth_noise(n: int, rng: np.random.Generator, amp: float, corr_pts: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d

    w = rng.normal(size=(n, 2))
    w = gaussian_filter1d(w, corr_pts, axis=0, mode="nearest")
    w /= w.std(0, keepdims=True) + 1e-12
    return amp * w


DEFAULT_BOUNDS = ((-0.40, 0.40), (-0.30, 0.30))


def overhand_curve(seed: int, rope: RopeConfig = RopeConfig(), bounds=DEFAULT_BOUNDS,
                   loop_size: tuple = (0.10, 0.16), spacing: float = 0.003) -> np.ndarray:
    """A loose overhand knot (open trefoil with tails), random size/pose/handedness.

    The trefoil x = sin t + 2 sin 2t, y = cos t - 2 cos 2t is cut on an outer
    lobe; the two ends turn outward into tails so the total length equals the
    rope length. Over/under alternate along the rope (a true overhand).
    """
    rng = np.random.default_rng(seed)
    r = rope.radius
    for _ in range(200):
        t_cut = np.pi / 3 + rng.uniform(-0.15, 0.15)  # outer lobe (radius 3)
        gap = rng.uniform(0.35, 0.6)
        t = np.linspace(t_cut + gap, t_cut + 2 * np.pi - gap, 600)
        P = np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t)], 1)
        size = rng.uniform(*loop_size)
        P *= size / 6.0  # trefoil spans ~6 units
        P = P * np.array([1.0, rng.uniform(0.8, 1.2)])  # mild anisotropy
        P = P + _smooth_noise(len(P), rng, 0.04 * size, 40)
        # Tails: leave the lobe going outward, spread apart.
        out_dir = np.array([np.sin(t_cut) + 2 * np.sin(2 * t_cut), np.cos(t_cut) - 2 * np.cos(2 * t_cut)])
        out_dir /= np.linalg.norm(out_dir)
        knot_len = arc_length(P)[-1]
        tail_len = (rope.length - knot_len) / 2
        if tail_len < 0.08:
            continue
        spread = rng.uniform(0.35, 0.9)
        tails = []
        pc = np.array([np.sin(t_cut) + 2 * np.sin(2 * t_cut), np.cos(t_cut) - 2 * np.cos(2 * t_cut)])
        pc = pc * size / 6.0
        for end in (0, -1):
            p0 = P[end]
            rel = p0 - pc
            sgn = 1.0 if out_dir[0] * rel[1] - out_dir[1] * rel[0] > 0 else -1.0
            t0 = (P[end] - P[end + 1]) if end == 0 else (P[-1] - P[-2])
            t0 = t0 / np.linalg.norm(t0)
            ang = sgn * spread
            d = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ out_dir
            bend_len = 0.06
            p1 = p0 + 0.5 * bend_len * t0 + 0.6 * bend_len * d
            seg = _hermite(p0, t0 * bend_len, p1, d * bend_len, 40)
            bl = arc_length(seg)[-1]
            rest = max(tail_len - bl, 0.01)
            curv = rng.uniform(-3, 3)  # gentle curvature of the tail (1/m)
            u = np.linspace(0, rest, 60)[1:]
            heading = np.arctan2(d[1], d[0]) + curv * u * sgn * 0.5
            straight = p1 + np.cumsum(np.stack([np.cos(heading), np.sin(heading)], 1) * (rest / 59), 0)
            tails.append(np.vstack([seg, straight]))
        xy = np.vstack([tails[0][::-1], P[1:-1], tails[1]])
        if rng.random() < 0.5:  # mirror image -> other handedness
            xy = xy * np.array([-1.0, 1.0])
        xy = resample_polyline(xy, spacing)
        xy = _scale_to_length(xy - xy[0], rope.length)
        xy = _place(xy, rng, bounds)
        if xy is None:
            continue
        flat = planar_diagram(np.c_[xy, np.zeros(len(xy))])
        if len(flat.crossings) != 3:
            continue
        if not _min_separation_ok(xy, flat, rope.diameter * 1.15):
            continue
        return resample_polyline(lift_over_strands(xy, r), spacing)
    raise RuntimeError("could not generate an overhand curve")


def _min_separation_ok(xy: np.ndarray, d, min_dist: float) -> bool:
    """Reject curves whose non-crossing strands touch (they'd merge in the image)."""
    from scipy.spatial import cKDTree

    s = arc_length(np.c_[xy, np.zeros(len(xy))])
    tree = cKDTree(xy)
    pairs = np.array(list(tree.query_pairs(min_dist)))
    if len(pairs) == 0:
        return True
    ds = np.abs(s[pairs[:, 0]] - s[pairs[:, 1]])
    pairs = pairs[ds > 2.5 * min_dist]
    if len(pairs) == 0:
        return True
    cx = np.array([c.point for c in d.crossings]) if d.crossings else np.zeros((0, 2))
    for i, j in pairs:
        m = 0.5 * (xy[i] + xy[j])
        if len(cx) == 0 or np.min(np.linalg.norm(cx - m, axis=1)) > 2.5 * min_dist:
            return False
    return True


def straight_curve(seed: int, rope: RopeConfig = RopeConfig(), bounds=DEFAULT_BOUNDS,
                   spacing: float = 0.003) -> np.ndarray:
    """A rope lying roughly straight (gently curved), no crossings."""
    rng = np.random.default_rng(seed)
    for _ in range(200):
        u = np.linspace(0, rope.length, 300)
        k = rng.uniform(-2.0, 2.0)
        heading = k * (u - u.mean()) * rng.uniform(0.3, 1.0)
        xy = np.cumsum(np.stack([np.cos(heading), np.sin(heading)], 1), 0) * (u[1] - u[0])
        xy = _scale_to_length(resample_polyline(xy, spacing), rope.length)
        xy = _place(xy, rng, bounds)
        if xy is not None:
            return np.c_[xy, np.full(len(xy), rope.radius)]
    raise RuntimeError("could not place straight rope")


def loop_curve(seed: int, rope: RopeConfig = RopeConfig(), bounds=DEFAULT_BOUNDS,
               spacing: float = 0.003, over_first: Optional[bool] = None) -> np.ndarray:
    """A rope with one loop (a single crossing), random size/pose/over-under."""
    rng = np.random.default_rng(seed)
    for _ in range(200):
        k = rng.uniform(1.8, 3.0)  # prolate cycloid x = t - k sin t, y = -k cos t
        c = rng.uniform(np.pi * 0.75, np.pi * 1.1)
        t = np.linspace(-c, c, 400)
        xy = np.stack([t - k * np.sin(t), -k * np.cos(t)], 1)
        xy *= rng.uniform(0.07, 0.11) / (2 * k)  # loop ~7-11 cm across
        # Straight tails along the end tangents.
        L = arc_length(np.c_[xy, np.zeros(len(xy))])[-1]
        tail = (rope.length - L) / 2
        if tail < 0.05:
            continue
        ta = xy[0] - xy[1]
        ta /= np.linalg.norm(ta)
        tb = xy[-1] - xy[-2]
        tb /= np.linalg.norm(tb)
        s = np.linspace(0, tail, 60)[1:, None]
        xy = np.vstack([(xy[0] + ta * s)[::-1], xy, xy[-1] + tb * s])
        if rng.random() < 0.5:
            xy = xy * np.array([-1.0, 1.0])
        xy = _scale_to_length(resample_polyline(xy, spacing), rope.length)
        xy = _place(xy, rng, bounds)
        if xy is None:
            continue
        flat = planar_diagram(np.c_[xy, np.zeros(len(xy))])
        if len(flat.crossings) != 1:
            continue
        of = bool(rng.random() < 0.5) if over_first is None else over_first
        return resample_polyline(lift_over_strands(xy, rope.radius, [of, not of]), spacing)
    raise RuntimeError("could not generate loop curve")


# ---------------------------------------------------------------- renderer ----
def _scene_xml(centerline: np.ndarray, cfg: Config, light_scale: float, light_dir: np.ndarray) -> str:
    r = cfg.rope.radius
    rc = " ".join(f"{v:.4f}" for v in cfg.rope.color_rgba)
    tc = " ".join(f"{v:.4f}" for v in cfg.table.color_rgba)
    hx, hy = cfg.table.half_size
    cam = cfg.camera
    geoms = []
    c = np.asarray(centerline, float)
    for a, b in zip(c[:-1], c[1:]):
        if np.linalg.norm(b - a) < 1e-6:
            continue
        geoms.append(
            f'<geom type="capsule" size="{r:.5f}" fromto="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f} '
            f'{b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" material="rope" contype="0" conaffinity="0"/>'
        )
    d = light_dir / np.linalg.norm(light_dir)
    lp = -d * 2.0
    ls = light_scale
    return f"""<mujoco>
<statistic extent="1" center="0 0 0"/>
<visual>
  <global offwidth="{cam.width_px}" offheight="{cam.height_px}"/>
  <map znear="0.05" zfar="3" shadowclip="1.5"/>
  <quality shadowsize="2048"/>
  <headlight ambient="{0.25 * ls:.3f} {0.25 * ls:.3f} {0.25 * ls:.3f}" diffuse="{0.25 * ls:.3f} {0.25 * ls:.3f} {0.25 * ls:.3f}" specular="0 0 0"/>
</visual>
<asset>
  <material name="rope" rgba="{rc}" specular="0.05" shininess="0.1" reflectance="0"/>
  <material name="table" rgba="{tc}" specular="0.05" shininess="0.1" reflectance="0"/>
</asset>
<worldbody>
  <light pos="{lp[0]:.3f} {lp[1]:.3f} {lp[2]:.3f}" dir="{d[0]:.3f} {d[1]:.3f} {d[2]:.3f}" directional="true"
         diffuse="{0.55 * ls:.3f} {0.55 * ls:.3f} {0.55 * ls:.3f}" specular="0.05 0.05 0.05" castshadow="true"/>
  <geom name="table" type="plane" size="{hx} {hy} 0.01" material="table" contype="0" conaffinity="0"/>
  <camera name="overhead" pos="0 0 {cam.height}" xyaxes="1 0 0 0 1 0" fovy="{cam.fovy_deg}"/>
  {''.join(geoms)}
</worldbody>
</mujoco>"""


def render_rope_scene(centerline: np.ndarray, config: Optional[Config] = None, seed: int = 0,
                      noise: bool = True, depth_dropout: float = 0.0) -> SensorFrame:
    """Render a static rope (capsule chain along `centerline`) on the table.

    The overhead MuJoCo camera matches ``CameraModel.overhead(...)`` (same pose,
    fovy, principal point at the image center). Depth is MuJoCo's depth buffer
    converted to linear camera-z meters (mujoco.Renderer undoes the reversed-Z
    projection using model znear/zfar/extent). With `noise`, the
    CameraConfig noise model is applied: per-frame lighting intensity jitter
    (light sources scaled by U[1-j, 1+j]), Gaussian RGB noise, Gaussian depth
    noise then depth quantization. `depth_dropout` sets that fraction of
    depth pixels to 0 (missing), like a real sensor's holes.
    """
    import mujoco

    cfg = config or Config()
    cam = cfg.camera
    rng = np.random.default_rng(seed)
    j = cam.lighting_jitter if noise else 0.0
    light_scale = 1.0 + rng.uniform(-j, j)
    light_dir = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), -1.0]) if noise \
        else np.array([0.0, 0.0, -1.0])
    model = mujoco.MjModel.from_xml_string(_scene_xml(centerline, cfg, light_scale, light_dir))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=cam.height_px, width=cam.width_px)
    try:
        renderer.update_scene(data, camera="overhead")
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera="overhead")
        depth = renderer.render().astype(np.float64)
    finally:
        renderer.close()
    if noise:
        rgb = rgb.astype(np.float64) + rng.normal(0.0, cam.rgb_noise_std, rgb.shape)
        rgb = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        depth = depth + rng.normal(0.0, cam.depth_noise_std, depth.shape)
        if cam.depth_quantization > 0:
            depth = np.round(depth / cam.depth_quantization) * cam.depth_quantization
    if depth_dropout > 0:
        depth[rng.random(depth.shape) < depth_dropout] = 0.0
    model_cam = CameraModel.overhead(cam.height, cam.width_px, cam.height_px, cam.fovy_deg)
    return SensorFrame(rgb=rgb, depth=depth.astype(np.float32), camera=model_cam,
                       ground_truth_centerline=np.asarray(centerline, float).copy())
