"""Mock drivers for testing the real-hardware layer without a robot.

`MockArm` tracks its commanded position (optionally with first-order lag),
`MockGripper` reports holding when closed (configurable), `MockLoadCell`
returns a force from a user function of time, and `MockCamera` returns a fixed
or callable frame. `FakeClock` advances time only when slept.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from knotbot.hardware.drivers import ArmDriver, Clock, GripperDriver, LoadCellDriver, RGBDCameraDriver


class FakeClock(Clock):
    def __init__(self, t0: float = 0.0):
        self.t = float(t0)

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.t += seconds


class MockArm(ArmDriver):
    def __init__(self, start=(0.0, 0.0, 0.1), lag: float = 0.0, fault: bool = False):
        self.pos = np.asarray(start, float).copy()
        self.lag = float(lag)  # 0 = reaches each command at once; 0.5 = halfway per command
        self.commands: list[np.ndarray] = []
        self.stopped = 0
        self.fault = fault
        self.jaw_angles: list[float] = []
        self.deadband = 0.0  # m, commands closer than this to the current position are ignored
        self.blocked_below_z: float | None = None  # simulate an obstacle: cannot go lower than this
        self.fail_after: int | None = None  # raise OSError after this many commands

    def position(self) -> np.ndarray:
        return self.pos.copy()

    def command_position(self, xyz) -> None:
        xyz = np.asarray(xyz, float)
        self.commands.append(xyz.copy())
        if self.fail_after is not None and len(self.commands) > self.fail_after:
            raise OSError("mock arm: lost communication")
        if np.linalg.norm(xyz - self.pos) <= self.deadband:
            return
        nxt = self.pos + (1.0 - self.lag) * (xyz - self.pos)
        if self.blocked_below_z is not None:
            nxt[2] = max(nxt[2], self.blocked_below_z)
        self.pos = nxt

    def set_jaw_angle(self, angle: float) -> None:
        self.jaw_angles.append(float(angle))

    def stop(self) -> None:
        self.stopped += 1

    def ok(self) -> bool:
        return not self.fault


class MockGripper(GripperDriver):
    def __init__(self, catches: bool | Callable[[], bool] = True):
        self.closed = False
        self.catches = catches
        self.events: list[str] = []
        self._holding = False

    def open(self) -> None:
        self.closed = False
        self._holding = False
        self.events.append("open")

    def close(self) -> None:
        self.closed = True
        self._holding = self.catches() if callable(self.catches) else bool(self.catches)
        self.events.append("close")

    def holding(self) -> bool:
        return self.closed and self._holding


class MockLoadCell(LoadCellDriver):
    def __init__(self, force: Callable[[], np.ndarray] | None = None):
        self.force = force or (lambda: np.zeros(3))

    def read_raw(self) -> np.ndarray:
        return np.asarray(self.force(), float)


class MockCamera(RGBDCameraDriver):
    def __init__(self, frame: Callable[[], tuple] | tuple):
        self.frame = frame
        self.n = 0

    def capture(self):
        self.n += 1
        return self.frame() if callable(self.frame) else self.frame


def mock_rig(config=None, calibration=None, camera=None, load_force=None, catches=True, clock=None,
             safety=None, grasp=None):
    """A complete RealArmPair on mock drivers (identity calibration unless given)."""
    from knotbot.config import Config
    from knotbot.core.types import CameraModel
    from knotbot.hardware.calibration import CameraCalibration, LoadCellCalibration, Pose, RigCalibration
    from knotbot.hardware.real import RealArmPair

    cfg = config or Config()
    if calibration is None:
        c = cfg.camera
        cam = CameraCalibration.from_model(CameraModel.overhead(c.height, c.width_px, c.height_px, c.fovy_deg))
        # Arm base frames at the nominal bases, axes aligned with the table.
        calibration = RigCalibration(
            camera=cam, arms=[Pose(t=[*cfg.workspace.arm_bases[k], 0.0]) for k in (0, 1)],
            load_cells=[LoadCellCalibration(), LoadCellCalibration()])
    park = ((-0.40, -0.28, 0.12), (0.40, -0.28, 0.12))
    arms = [MockArm(start=calibration.arms[k].from_table(np.asarray(park[k], float))) for k in (0, 1)]
    grippers = [MockGripper(catches), MockGripper(catches)]
    forces = load_force or [None, None]
    cells = [MockLoadCell(forces[0]), MockLoadCell(forces[1])]
    camera = camera or MockCamera((np.zeros((cfg.camera.height_px, cfg.camera.width_px, 3), np.uint8),
                                   np.full((cfg.camera.height_px, cfg.camera.width_px), cfg.camera.height,
                                           np.float32)))
    rig = RealArmPair(cfg, calibration, arms, grippers, cells, camera, safety=safety, grasp=grasp,
                      clock=clock or FakeClock())
    return rig
