"""Perception interface: sensor frame -> Observation (ordered centerline + crossings)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from typing import Optional

import numpy as np

from knotbot.core.types import Observation, SensorFrame


class Perception(ABC):
    name: str = "base"

    @abstractmethod
    def perceive(self, frame: SensorFrame) -> Observation:
        """Estimate the rope state. Must return an Observation (valid=False on failure)."""

    def rough_rope_points(self, frame: SensorFrame) -> Optional[np.ndarray]:
        """Unordered rope surface points (N, 3): world xy and height of the rope top
        above the table. Used for recovery moves when `perceive` is invalid.
        Returns None if not supported."""
        return None
