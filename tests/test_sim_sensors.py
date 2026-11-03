import numpy as np
import pytest

from knotbot.config import CameraConfig, ForceSensorConfig
from knotbot.sim.sensors import CameraNoise, ForceSensor


def test_force_bias_is_constant_per_episode_and_seeded():
    cfg = ForceSensorConfig()
    a = ForceSensor(cfg, np.random.default_rng(7))
    b = ForceSensor(cfg, np.random.default_rng(7))
    assert np.allclose(a.bias, b.bias)
    biases = np.array([ForceSensor(cfg, np.random.default_rng(s)).bias for s in range(400)])
    assert biases.std() == pytest.approx(cfg.bias_std, rel=0.1)
    bias0 = a.bias.copy()
    for _ in range(50):
        a.update(np.ones(3), 0.002)
        a.read()
    assert np.allclose(a.bias, bias0)


def test_force_noise_and_quantization():
    cfg = ForceSensorConfig()
    s = ForceSensor(cfg, np.random.default_rng(0))
    for _ in range(2000):
        s.update(np.array([1.0, -2.0, 0.5]), 0.002)
    reads = np.array([s.read().vector for _ in range(5000)])
    assert np.allclose(reads.mean(0), np.array([1.0, -2.0, 0.5]) + s.bias, atol=0.01)
    assert reads.std(0) == pytest.approx(np.full(3, cfg.noise_std), rel=0.08)
    q = reads / cfg.quantization
    assert np.allclose(q, np.round(q), atol=1e-6)


def test_force_first_order_lag():
    cfg = ForceSensorConfig(noise_std=0.0, bias_std=0.0, quantization=0.0, time_constant=0.03)
    s = ForceSensor(cfg, np.random.default_rng(0))
    dt = 0.002
    for _ in range(int(round(0.03 / dt))):  # one time constant
        s.update(np.array([0.0, 0.0, 10.0]), dt)
    assert s.read().vector[2] == pytest.approx(10.0 * (1 - np.exp(-1)), rel=1e-6)
    # Rate-independent: one big update equals many small ones.
    s2 = ForceSensor(cfg, np.random.default_rng(0))
    s2.update(np.array([0.0, 0.0, 10.0]), 0.03)
    assert s2.read().vector[2] == pytest.approx(s.read().vector[2], rel=1e-9)


def test_camera_noise_statistics():
    cfg = CameraConfig()
    noise = CameraNoise(cfg, np.random.default_rng(3))
    depth = np.full((240, 320), 0.8903, np.float32)
    d = noise.apply_depth(depth)
    assert d.dtype == np.float32
    assert abs(float(d.mean()) - 0.8903) < 2e-4
    # Gaussian std 1 mm + quantization 1 mm (uniform var q^2/12) -> ~1.04 mm.
    assert float(d.std()) == pytest.approx(np.sqrt(cfg.depth_noise_std ** 2 + cfg.depth_quantization ** 2 / 12),
                                           rel=0.1)
    rgb = np.full((240, 320, 3), 128, np.uint8)
    means, stds = [], []
    for _ in range(40):
        out = noise.apply_rgb(rgb).astype(float)
        means.append(out.mean())
        stds.append(out[100:140, 140:180].std())
    means = np.array(means)
    # Per-frame brightness varies by up to +-lighting_jitter.
    assert means.std() > 0.3 * cfg.lighting_jitter * 128 / np.sqrt(3)
    assert np.all(np.abs(means / 128 - 1) <= cfg.lighting_jitter + 0.01)
    assert np.median(stds) == pytest.approx(cfg.rgb_noise_std, rel=0.25)
