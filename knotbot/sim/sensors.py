"""Sensor noise models for the simulated wrist load cells and RGB-D camera.

These are generic, uncalibrated models (see config.py): a real load cell and
depth camera must be characterised and these parameters refit.
"""

from __future__ import annotations

import numpy as np

from knotbot.config import CameraConfig, ForceSensorConfig
from knotbot.core.types import ForceSample


class ForceSensor:
    """3-axis wrist load cell.

    reading = quantize(lowpass(true_force) + bias + noise)

    * bias: constant per episode (per sensor instance), N(0, bias_std) per axis.
    * low-pass: first-order, time constant `time_constant`, discretised exactly
      (alpha = 1 - exp(-dt / tau)) so it is correct for any update rate.
    * noise: fresh N(0, noise_std) per axis on every read.
    * quantization: rounded to multiples of `quantization`.
    """

    def __init__(self, cfg: ForceSensorConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.bias = rng.normal(0.0, cfg.bias_std, size=3) if cfg.bias_std > 0 else np.zeros(3)
        self.filtered = np.zeros(3)

    def reset(self, value: np.ndarray | None = None) -> None:
        self.filtered = np.zeros(3) if value is None else np.asarray(value, dtype=float).copy()

    def update(self, true_force: np.ndarray, dt: float) -> None:
        tau = self.cfg.time_constant
        alpha = 1.0 if tau <= 0 else 1.0 - np.exp(-dt / tau)
        self.filtered = self.filtered + alpha * (np.asarray(true_force, dtype=float) - self.filtered)

    def read(self, time: float = 0.0) -> ForceSample:
        v = self.filtered + self.bias
        if self.cfg.noise_std > 0:
            v = v + self.rng.normal(0.0, self.cfg.noise_std, size=3)
        q = self.cfg.quantization
        if q > 0:
            v = np.round(v / q) * q
        return ForceSample(vector=v, time=time)


class CameraNoise:
    """Noise for a rendered RGB-D frame.

    * depth: + N(0, depth_noise_std) per pixel, then quantized to
      depth_quantization. (Real sensors also have holes at depth edges, flying
      pixels and range-dependent noise; not modelled.)
    * rgb: one global brightness gain per frame, uniform in
      [1 - lighting_jitter, 1 + lighting_jitter], times a mild random linear
      illumination gradient across the image, then + N(0, rgb_noise_std) per
      pixel/channel, clipped to uint8.
    """

    def __init__(self, cfg: CameraConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng

    def apply_depth(self, depth: np.ndarray) -> np.ndarray:
        c = self.cfg
        d = depth.astype(np.float32, copy=True)
        if c.depth_noise_std > 0:
            d += self.rng.normal(0.0, c.depth_noise_std, size=d.shape).astype(np.float32)
        if c.depth_quantization > 0:
            d = (np.round(d / c.depth_quantization) * c.depth_quantization).astype(np.float32)
        return d

    def apply_rgb(self, rgb: np.ndarray) -> np.ndarray:
        c = self.cfg
        img = rgb.astype(np.float32)
        h, w = img.shape[:2]
        j = c.lighting_jitter
        if j > 0:
            gain = self.rng.uniform(1.0 - j, 1.0 + j)
            gx, gy = self.rng.uniform(-0.5 * j, 0.5 * j, size=2)
            xs = np.linspace(-0.5, 0.5, w, dtype=np.float32)
            ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)
            field = gain * (1.0 + gx * xs[None, :] + gy * ys[:, None])
            img *= field[:, :, None]
        if c.rgb_noise_std > 0:
            img += self.rng.normal(0.0, c.rgb_noise_std, size=img.shape).astype(np.float32)
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    def apply(self, rgb: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.apply_rgb(rgb), self.apply_depth(depth)
