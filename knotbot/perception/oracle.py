"""Oracle perception: simulator ground truth plus smooth noise (an upper bound).

Reads ``frame.ground_truth_centerline`` (simulation only). The noise is spatially
correlated along the rope (Gaussian-smoothed white noise, correlation length a
few cm), so it shifts strands as a whole instead of jittering single points,
which would create fake crossings. The orientation is reversed at random because
a real perception system cannot know which end is "A".
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d

from knotbot.config import RopeConfig
from knotbot.core.types import Observation, SensorFrame
from knotbot.perception.base import Perception
from knotbot.topology.diagram import arc_length, planar_diagram


def _resample(points: np.ndarray, spacing: float) -> np.ndarray:
    s = arc_length(points)
    n = max(int(round(s[-1] / spacing)), 1) + 1
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, points[:, k]) for k in range(3)], axis=1)


def _correlated_noise(s: np.ndarray, dims: int, std: float, corr_len: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Noise along arc length s with Gaussian correlation length `corr_len` and
    marginal standard deviation `std`."""
    if std <= 0 or len(s) < 2:
        return np.zeros((len(s), dims))
    ds = max(float(np.median(np.diff(s))), 1e-6)
    sigma_pts = max(corr_len / ds, 0.5)
    pad = int(4 * sigma_pts) + 1
    w = rng.normal(size=(len(s) + 2 * pad, dims))
    w = gaussian_filter1d(w, sigma_pts, axis=0, mode="wrap")[pad:-pad]
    # Smoothing reduces the variance; rescale to the requested std
    # (theoretical factor for a Gaussian kernel, robust for short ropes).
    w *= std / np.sqrt(1.0 / (2.0 * np.sqrt(np.pi) * sigma_pts))
    return w


class OraclePerception(Perception):
    name = "oracle"

    def __init__(self, rope_cfg: Optional[RopeConfig] = None, noise_xy: float = 0.002,
                 noise_z: float = 0.001, seed: Optional[int] = None,
                 corr_len: float = 0.04, spacing: float = 0.005, random_reverse: bool = True):
        self.rope_cfg = rope_cfg or RopeConfig()
        self.noise_xy = noise_xy
        self.noise_z = noise_z
        self.corr_len = corr_len
        self.spacing = spacing
        self.random_reverse = random_reverse
        self.rng = np.random.default_rng(seed)

    def perceive(self, frame: SensorFrame) -> Observation:
        gt = frame.ground_truth_centerline
        if gt is None or len(gt) < 2:
            empty = np.zeros((2, 3))
            return Observation(diagram=planar_diagram(empty), source="oracle", valid=False,
                               notes="no ground-truth centerline in frame")
        c = _resample(np.asarray(gt, float), self.spacing)
        s = arc_length(c)
        c = c.copy()
        c[:, :2] += _correlated_noise(s, 2, self.noise_xy, self.corr_len, self.rng)
        c[:, 2] += _correlated_noise(s, 1, self.noise_z, self.corr_len, self.rng)[:, 0]
        c[:, 2] = np.maximum(c[:, 2], self.rope_cfg.radius * 0.5)
        reversed_ = bool(self.random_reverse and self.rng.random() < 0.5)
        if reversed_:
            c = c[::-1].copy()
        return Observation(diagram=planar_diagram(c), source="oracle", valid=True,
                           notes="reversed" if reversed_ else "")
