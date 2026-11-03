"""Camera (RGB-D) perception on rendered synthetic scenes.

Thresholds reflect measured accuracy (see the module docstring of
knotbot/perception/image.py and the perception report); they are set a bit
below the measured rates so the test is not flaky, but well above chance.
"""

import numpy as np
import pytest

from knotbot.config import Config
from knotbot.core.types import SensorFrame
from knotbot.perception.evaluate import compare_observation, summarize
from knotbot.perception.image import CameraPerception
from knotbot.perception.synthetic import (loop_curve, overhand_curve, render_rope_scene,
                                          straight_curve)

CFG = Config()


def _run(curves, seed0=0, **render_kw):
    cp = CameraPerception(CFG)
    out = []
    for k, c in enumerate(curves):
        f = render_rope_scene(c, CFG, seed=seed0 + k, **render_kw)
        obs = cp.perceive(f)
        assert obs.source == "camera"
        out.append(compare_observation(obs, c))
    return out


def test_render_matches_camera_model():
    c = straight_curve(1)
    f = render_rope_scene(c, CFG, noise=False)
    cam = f.camera
    # Table depth equals the camera height everywhere away from the rope.
    uv, _ = cam.project(c)
    vv, uu = np.mgrid[0:cam.height, 0:cam.width]
    d = np.min(np.hypot(uu[..., None] - uv[None, None, ::5, 0], vv[..., None] - uv[None, None, ::5, 1]), axis=2)
    table = d > 25
    assert np.allclose(f.depth[table], CFG.camera.height, atol=2e-4)
    # The rope top (z = 2r) projects where the depth image shows it, at depth H - 2r.
    top = c + np.array([0, 0, CFG.rope.radius])
    uv, z = cam.project(top)
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    assert np.allclose(f.depth[vi, ui], z, atol=5e-4)
    # ... and is blue in the RGB image.
    rgb = f.rgb[vi, ui].astype(int)
    assert np.all(rgb[:, 2] > rgb[:, 0] + 60)


def test_render_noise_model():
    f = render_rope_scene(straight_curve(2), CFG, seed=5)
    q = CFG.camera.depth_quantization
    assert np.allclose(np.round(f.depth / q) * q, f.depth, atol=1e-5)
    patch = f.depth[:40, :40].astype(float)
    assert 0.5 * CFG.camera.depth_noise_std < patch.std() < 2.5 * CFG.camera.depth_noise_std
    # Lighting jitter changes overall brightness between frames.
    a = render_rope_scene(straight_curve(2), CFG, seed=1).rgb[:40, :40].mean()
    b = render_rope_scene(straight_curve(2), CFG, seed=2).rgb[:40, :40].mean()
    c = render_rope_scene(straight_curve(2), CFG, seed=3).rgb[:40, :40].mean()
    assert max(a, b, c) - min(a, b, c) > 3.0


def test_camera_straight_and_loop():
    res = _run([straight_curve(s) for s in range(3)] + [loop_curve(s) for s in range(6)], seed0=10)
    for m in res[:3]:
        assert m["valid"] and m["n_obs"] == 0
        assert m["xy_error_mean"] < 0.002
        assert abs(m["length_error"]) < 0.03
    s = summarize(res[3:])
    assert s["valid_rate"] == 1.0
    assert s["topology_accuracy"] >= 5 / 6
    assert s["xy_error_mean_valid"] < 0.002


def test_camera_overhand_knots():
    res = _run([overhand_curve(s) for s in range(100, 112)], seed0=100)
    s = summarize(res)
    assert s["valid_rate"] >= 11 / 12
    assert s["topology_accuracy"] >= 10 / 12
    assert s["over_under_accuracy"] >= 0.9
    assert s["xy_error_mean_valid"] < 0.003  # target: < 3 mm
    assert s["length_error_abs_mean_valid"] < 0.03


def test_camera_on_generator_knots():
    gen = pytest.importorskip("knotbot.knots.generator")
    curves = [gen.generate_overhand(s, CFG.rope, CFG.workspace).centerline for s in range(10)]
    s = summarize(_run(curves, seed0=200))
    assert s["valid_rate"] >= 0.8
    assert s["topology_accuracy"] >= 0.7
    assert s["xy_error_mean_valid"] < 0.003


def test_camera_robust_to_lighting_and_depth_holes():
    curves = [overhand_curve(s) for s in range(300, 303)]
    cp = CameraPerception(CFG)
    for k, c in enumerate(curves):
        f = render_rope_scene(c, CFG, seed=k, depth_dropout=0.02)
        for gain in (0.85, 1.15):
            rgb = np.clip(f.rgb.astype(float) * gain, 0, 255).astype(np.uint8)
            g = SensorFrame(rgb=rgb, depth=f.depth, camera=f.camera)  # no ground truth
            m = compare_observation(cp.perceive(g), c)
            assert m["topology_correct"], (k, gain, m)
            assert m["xy_error_mean"] < 0.003


def test_camera_reports_failure_without_rope():
    f = render_rope_scene(straight_curve(0), CFG, seed=0)
    cam = f.camera
    empty = SensorFrame(rgb=np.full_like(f.rgb, 230), depth=np.full_like(f.depth, CFG.camera.height),
                        camera=cam)
    obs = CameraPerception(CFG).perceive(empty)
    assert not obs.valid and obs.notes
    # A rope cut in two by a missing stretch: two pieces -> 4 ends, or an implausible length.
    rgb = f.rgb.copy()
    depth = f.depth.copy()
    uv, _ = cam.project(f.ground_truth_centerline)
    mid = uv[len(uv) // 2]
    vv, uu = np.mgrid[0:cam.height, 0:cam.width]
    hole = np.hypot(uu - mid[0], vv - mid[1]) < 60
    rgb[hole] = 230
    depth[hole] = CFG.camera.height
    obs = CameraPerception(CFG).perceive(SensorFrame(rgb=rgb, depth=depth, camera=cam))
    assert not obs.valid


def _hairpin_curve(gap=0.0102, leg=0.10, length=0.8):
    """Rope folded back on itself with touching legs (a hairpin), then turning away."""
    from knotbot.perception.synthetic import resample_polyline
    from knotbot.topology.diagram import arc_length
    a = np.stack([np.linspace(-0.30, 0.05, 200), np.zeros(200)], 1)
    th = np.linspace(np.pi / 2, -np.pi / 2, 40)
    fold = np.stack([0.05 + gap / 2 * np.cos(th), -gap / 2 + gap / 2 * np.sin(th)], 1)
    b = np.stack([np.linspace(0.05, 0.05 - leg, 100), np.full(100, -gap)], 1)
    R, c0 = 0.03, np.array([0.05 - leg, -gap - 0.03])
    th2 = np.linspace(np.pi / 2, np.pi, 30)
    turn = np.stack([c0[0] + R * np.cos(th2), c0[1] + R * np.sin(th2)], 1)
    pts = np.vstack([a, fold, b, turn])
    rest = length - arc_length(np.c_[pts, np.zeros(len(pts))])[-1]
    d = (pts[-1] - pts[-2]) / np.linalg.norm(pts[-1] - pts[-2])
    pts = np.vstack([pts, pts[-1] + np.linspace(0, rest, 100)[1:, None] * d])
    pts = resample_polyline(pts, 0.003)
    return np.c_[pts, np.full(len(pts), CFG.rope.radius)]


def test_camera_hairpin_never_confidently_wrong():
    # Mid-episode states often contain a fold whose two legs touch; the mask then
    # merges them into one dead-end branch. Perception must not report a wrong diagram.
    c = _hairpin_curve()
    res = _run([c, c, c], seed0=0)
    assert all(m["topology_correct"] or not m["valid"] for m in res)
    assert sum(m["topology_correct"] for m in res) >= 2
