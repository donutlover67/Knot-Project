"""Perception interface: sensor frame -> Observation (ordered centerline + crossings)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from knotbot.core.types import Observation, SensorFrame


class Perception(ABC):
    name: str = "base"

    @abstractmethod
    def perceive(self, frame: SensorFrame) -> Observation:
        """Estimate the rope state. Must return an Observation (valid=False on failure)."""
