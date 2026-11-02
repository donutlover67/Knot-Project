"""Hardware interface for two arms, their wrist load cells and the overhead camera.

The planner and controller talk only to this interface. A simulated version
lives in `sim_arms.py`; a real robot later gets its own subclass, and nothing
in `planner/`, `control/`, `perception/` or `topology/` should need to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from knotbot.config import WorkspaceConfig
from knotbot.core.types import ForceSample, SensorFrame


@dataclass
class GraspOutcome:
    success: bool
    reason: str = ""  # e.g. "no rope within capture radius", "missed", "unreachable"


class ArmPair(ABC):
    """Two arms (index 0 and 1), each with a gripper and a wrist load cell."""

    workspace: WorkspaceConfig
    control_period: float  # seconds per `step_toward` call

    @abstractmethod
    def capture(self) -> SensorFrame:
        """Take an RGB-D picture from the overhead camera."""

    @abstractmethod
    def grasp(self, arm: int, xy: np.ndarray) -> GraspOutcome:
        """Move the open gripper above `xy`, descend to the table, close.

        On success the gripper holds the rope at table height and stays there.
        Fails (without holding anything) if `xy` is out of reach or no rope is
        within the gripper's capture radius.
        """

    @abstractmethod
    def step_toward(self, arm: int, target_xyz: np.ndarray, max_speed: float) -> None:
        """Advance one control period, moving `arm` toward `target_xyz`.

        The other arm holds still. Time advances by `control_period`.
        """

    @abstractmethod
    def hold(self) -> None:
        """Advance one control period with both arms holding still."""

    @abstractmethod
    def read_force(self, arm: int) -> ForceSample:
        """Filtered load cell reading at `arm` (force from the rope on the gripper)."""

    @abstractmethod
    def is_holding(self, arm: int) -> bool:
        """True while the gripper still holds the rope (False after a slip)."""

    @abstractmethod
    def release(self, arm: int) -> None:
        """Open the gripper and move it up out of the way."""

    @abstractmethod
    def gripper_position(self, arm: int) -> np.ndarray:
        """Current gripper (fingertip) position, world frame (3,)."""

    def can_reach(self, arm: int, xyz: np.ndarray) -> bool:
        base = np.asarray(self.workspace.arm_bases[arm], dtype=float)
        p = np.asarray(xyz, dtype=float)
        horiz = float(np.linalg.norm(p[:2] - base))
        z_ok = len(p) < 3 or p[2] <= self.workspace.max_lift + 1e-9
        return horiz <= self.workspace.reach and z_ok

    def healthy(self) -> bool:
        """False if the hardware (or simulation) is in a bad state."""
        return True
