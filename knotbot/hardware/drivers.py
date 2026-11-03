"""Device driver interfaces for the real machine.

These are the only classes to implement for a specific robot. Everything above
them (safety, calibration, force filtering, the untying method) is shared.

Frames: every driver works in its OWN native frame (an arm in its base frame,
a load cell in its sensor frame). `knotbot.hardware.calibration` holds the
transforms into the table frame, so drivers never need to know about the table.

Units: meters, seconds, newtons. Convert in the driver if the device uses others.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ArmDriver(ABC):
    """Position-controlled arm. Positions are of the gripper tool point, arm base frame."""

    @abstractmethod
    def position(self) -> np.ndarray:
        """Current tool-point position (3,), arm base frame, meters."""

    @abstractmethod
    def command_position(self, xyz: np.ndarray) -> None:
        """Start moving the tool point to `xyz` (arm base frame). Must not block.

        Called once per control period with a target at most one period's worth
        of motion away, so the arm only needs a simple position servo.
        """

    @abstractmethod
    def set_jaw_angle(self, angle: float) -> None:
        """Rotate the wrist so the jaws close along `angle` (rad, in the arm base frame's
        xy plane, from its +x axis). Blocks until done. Angles differing by pi are the
        same jaw orientation; the driver may use whichever is closer."""

    @abstractmethod
    def stop(self) -> None:
        """Stop all motion now (hold position)."""

    def ok(self) -> bool:
        """False if the arm reports a fault (overcurrent, lost communication, ...)."""
        return True


class GripperDriver(ABC):
    """Parallel-jaw gripper ("tweezers")."""

    @abstractmethod
    def open(self) -> None:
        """Open fully. May block until open (well under one second)."""

    @abstractmethod
    def close(self) -> None:
        """Close with the configured grip force. May block until closed."""

    @abstractmethod
    def holding(self) -> bool:
        """True if the jaws are closed on an object (e.g. jaw gap > a small threshold)."""


class LoadCellDriver(ABC):
    """Wrist force sensor between arm and gripper."""

    @abstractmethod
    def read_raw(self) -> np.ndarray:
        """Latest raw reading (3,), sensor frame, sensor units (counts or N)."""


class RGBDCameraDriver(ABC):
    """Overhead color + depth camera, depth registered to the color image."""

    @abstractmethod
    def capture(self) -> tuple[np.ndarray, np.ndarray]:
        """(rgb uint8 HxWx3, depth float32 HxW in meters along the optical axis; 0 or NaN = no data).

        Images must be rectified (lens distortion removed) and depth registered
        to the color image: the calibration uses an ideal pinhole model.
        """


class Clock(ABC):
    @abstractmethod
    def now(self) -> float:
        """Monotonic time in seconds."""

    @abstractmethod
    def sleep(self, seconds: float) -> None:
        """Sleep (no-op for non-positive values)."""


class SystemClock(Clock):
    def now(self) -> float:
        import time

        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        import time

        if seconds > 0:
            time.sleep(seconds)
