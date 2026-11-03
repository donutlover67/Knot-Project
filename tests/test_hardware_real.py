"""Real-hardware layer on mock drivers: calibration math, safety, grasp/release, forces, timing."""

import json

import numpy as np
import pytest

from knotbot.config import Config
from knotbot.core.types import CameraModel
from knotbot.hardware.calibration import (
    CameraCalibration,
    LoadCellCalibration,
    Pose,
    RigCalibration,
    calibrate_arm_base,
    calibrate_camera_pose,
    fit_load_cell,
    fit_rigid_transform,
)
from knotbot.hardware.mock import FakeClock, mock_rig
from knotbot.hardware.real import SafetyConfig, SafetyStop


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# ------------------------------------------------------------- calibration --
def test_rigid_fit_recovers_transform_and_reports_residual():
    rng = np.random.default_rng(0)
    R = _rot_z(0.7) @ np.array([[1, 0, 0], [0, np.cos(0.2), -np.sin(0.2)], [0, np.sin(0.2), np.cos(0.2)]])
    t = np.array([0.1, -0.2, 0.5])
    src = rng.uniform(-0.3, 0.3, (8, 3))
    R2, t2, rms = fit_rigid_transform(src, src @ R.T + t)
    assert np.allclose(R2, R, atol=1e-9) and np.allclose(t2, t, atol=1e-9) and rms < 1e-9
    _, _, rms_noisy = fit_rigid_transform(src, src @ R.T + t + rng.normal(0, 0.001, src.shape))
    assert 0.0003 < rms_noisy < 0.003
    assert np.isclose(np.linalg.det(R2), 1.0)


def test_rigid_fit_rejects_degenerate_points():
    line = np.c_[np.linspace(0, 1, 5), np.zeros(5), np.zeros(5)]
    with pytest.raises(ValueError):
        fit_rigid_transform(line, line)
    with pytest.raises(ValueError):
        fit_rigid_transform(np.zeros((2, 3)), np.zeros((2, 3)))


def test_camera_pose_calibration_from_table_markers():
    truth = CameraModel.overhead(0.9, 640, 480, 45.0)
    truth.R_wc = _rot_z(0.05) @ truth.R_wc  # slightly rotated mount
    truth.t_wc = np.array([0.01, -0.02, 0.9])
    markers = np.array([[-0.3, -0.2, 0], [0.3, -0.2, 0], [0.3, 0.2, 0], [-0.3, 0.2, 0], [0.0, 0.0, 0.0]])
    uv, depth = truth.project(markers)
    guess = CameraCalibration(truth.fx, truth.fy, truth.cx, truth.cy, 640, 480, Pose())
    cal, rms = calibrate_camera_pose(guess, uv, depth, markers)
    assert rms < 1e-9
    assert np.allclose(cal.model().R_wc, truth.R_wc, atol=1e-9)
    assert np.allclose(cal.model().t_wc, truth.t_wc, atol=1e-9)


def test_arm_base_calibration():
    pose_true = Pose(_rot_z(np.pi / 2).tolist(), [-0.45, 0.0, 0.0])
    markers = np.array([[-0.2, -0.1, 0], [-0.1, 0.15, 0], [0.05, 0.0, 0], [-0.25, 0.2, 0.05]])
    touched = np.array([pose_true.from_table(m) for m in markers])
    pose, rms = calibrate_arm_base(touched, markers)
    assert rms < 1e-9
    assert np.allclose(pose.to_table(touched[1]), markers[1], atol=1e-9)


def test_load_cell_fit_and_conversion():
    unloaded = np.array([[100.0, 50.0, -20.0]] * 5)
    loaded = unloaded + np.array([0.0, 0.0, -400.0])  # 0.5 kg hanging along sensor -z
    cal = fit_load_cell(unloaded, loaded, 0.5, axis=2)
    assert np.isclose(cal.scale[2], 0.5 * 9.81 / 400.0)
    assert np.allclose(cal.to_newtons(unloaded[0]), 0.0)
    assert np.isclose(np.linalg.norm(cal.to_newtons(loaded[0])), 0.5 * 9.81)
    with pytest.raises(ValueError):
        fit_load_cell(unloaded, unloaded, 0.5, axis=0)


def test_rig_calibration_roundtrip(tmp_path):
    cam = CameraCalibration.from_model(CameraModel.overhead(0.9, 640, 480, 45.0))
    rig = RigCalibration(cam, [Pose(), Pose(_rot_z(1.0).tolist(), [0.4, 0, 0])],
                         [LoadCellCalibration(), LoadCellCalibration(scale=[2, 2, 2])])
    rig.save(tmp_path / "c.json")
    back = RigCalibration.load(tmp_path / "c.json")
    assert np.allclose(back.camera.model().R_wc, cam.model().R_wc)
    assert np.allclose(back.arms[1].R, rig.arms[1].R) and back.load_cells[1].scale == [2, 2, 2]


# --------------------------------------------------------------- the rig ----
def test_grasp_sequence_and_release():
    rig = mock_rig()
    out = rig.grasp(0, np.array([-0.1, 0.05]))
    assert out.success and rig.is_holding(0)
    g = rig.grippers[0]
    assert g.events[:2] == ["open", "close"]
    assert np.allclose(rig.gripper_position(0), [-0.1, 0.05, rig.cfg.rope.radius], atol=2e-3)
    # every command stayed inside the safety box and above the floor
    cmds = np.array(rig.arms[0].commands)
    assert np.all(cmds >= np.array(rig.safety.box_min) - 1e-12) and np.all(cmds <= np.array(rig.safety.box_max) + 1e-12)
    rig.release(0)
    assert not rig.is_holding(0) and g.events[-1] == "open"
    assert np.allclose(rig.gripper_position(0), rig.gcfg.park[0], atol=2e-3)


def test_grasp_miss_and_unreachable():
    rig = mock_rig(catches=False)
    out = rig.grasp(0, np.array([-0.1, 0.0]))
    assert not out.success and out.reason == "missed" and rig.grippers[0].events[-1] == "open"
    assert rig.grasp(0, np.array([0.40, 0.0])).reason == "unreachable"  # 0.85 m from arm 0's base


def test_step_respects_speed_box_and_floor():
    rig = mock_rig()
    p0 = rig.gripper_position(1)
    rig.step_toward(1, np.array([0.0, 0.0, -0.5]), max_speed=10.0)  # asks for too fast and below the table
    step = np.linalg.norm(rig.gripper_position(1) - p0)
    assert step <= rig.safety.max_speed * rig.control_period + 1e-12
    for _ in range(400):
        rig.step_toward(1, np.array([0.0, 0.0, -0.5]), max_speed=0.1)
    assert np.isclose(rig.gripper_position(1)[2], rig.safety.z_floor)


def test_control_period_timing_on_fake_clock():
    clock = FakeClock()
    rig = mock_rig(clock=clock)
    t0 = clock.now()
    for _ in range(10):
        rig.hold()
    assert np.isclose(clock.now() - t0, 10 * rig.control_period)


def test_force_filter_and_calibrated_conversion():
    cfg = Config()
    from knotbot.hardware.mock import mock_rig as mk

    rig = mk(config=cfg, load_force=[lambda: np.array([0.0, 0.0, 200.0]), None])
    rig.calib.load_cells[0] = LoadCellCalibration(scale=[0.01, 0.01, 0.01], zero=[0, 0, 0],
                                                  R_sensor_to_table=_rot_z(np.pi / 2).tolist())
    rig.calib.load_cells[0].R_sensor_to_table = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]).tolist()
    for _ in range(50):
        rig.hold()
    f = rig.read_force(0).vector
    assert np.allclose(f, [0.0, -2.0, 0.0], atol=1e-3)


def test_hard_force_limit_trips_and_latches():
    level = {"f": 0.0}
    rig = mock_rig(load_force=[lambda: np.array([level["f"], 0, 0]), None], safety=SafetyConfig(hard_force_limit=10))
    rig.hold()
    level["f"] = 40.0
    with pytest.raises(SafetyStop):
        for _ in range(20):
            rig.hold()
    assert not rig.healthy()
    assert rig.arms[0].stopped and rig.arms[1].stopped
    assert all(g.events and g.events[-1] == "open" for g in rig.grippers)
    with pytest.raises(SafetyStop):
        rig.hold()
    level["f"] = 0.0  # operator cleared the jam
    rig.reset_safety()  # must not re-trip on the stale filtered force
    rig.hold()
    assert rig.healthy() and np.linalg.norm(rig.read_force(0).vector) < 1e-9


def test_arm_fault_stops_rig():
    rig = mock_rig()
    rig.arms[1].fault = True
    with pytest.raises(SafetyStop):
        rig.hold()


def test_arm_frame_calibration_is_applied():
    rig = mock_rig()
    rig.calib.arms[1] = Pose(_rot_z(np.pi).tolist(), [0.45, 0.0, 0.0])  # arm 1 base faces the table
    rig.arms[1].pos = np.array([0.2, 0.0, 0.05])  # 0.2 m in front of its base
    assert np.allclose(rig.gripper_position(1), [0.25, 0.0, 0.05])
    rig.step_toward(1, np.array([0.25, 0.0, 0.10]), max_speed=0.1)
    assert rig.arms[1].commands[-1][2] > 0.05  # moved up in its own frame too


def test_capture_marks_missing_depth_as_nan():
    from knotbot.hardware.mock import MockCamera

    rgb = np.zeros((480, 640, 3), np.uint8)
    depth = np.full((480, 640), 0.9, np.float32)
    depth[0, 0] = 0.0
    rig = mock_rig(camera=MockCamera((rgb, depth)))
    f = rig.capture()
    assert np.isnan(f.depth[0, 0]) and f.depth[1, 1] == np.float32(0.9)


def test_end_pull_test_on_rig():
    from knotbot.control.end_pull import end_pull_test

    rig = mock_rig()
    ends = np.array([[-0.15, 0.05], [0.12, -0.03]])
    res = end_pull_test(rig, ends, rig.cfg.control, rig.cfg.rope.length, rig.cfg.rope.radius)
    assert res.untied and res.status == "passed"
    assert np.isclose(res.separation, 0.93 * rig.cfg.rope.length, atol=0.005)
    assert not rig.is_holding(0) and not rig.is_holding(1)

    # A knot: tension grows once the ends are more than 0.6 m apart.
    def tension_of(arm):
        def f():
            if not (rig2.grippers[0].holding() and rig2.grippers[1].holding()):  # rope taut only when both hold
                return np.zeros(3)
            sep = np.linalg.norm(rig2.gripper_position(1)[:2] - rig2.gripper_position(0)[:2])
            return np.array([(1 if arm else -1) * max(0.0, sep - 0.6) * 200.0, 0, 0])
        return f

    rig2 = mock_rig(load_force=[tension_of(0), tension_of(1)])
    res2 = end_pull_test(rig2, ends, rig2.cfg.control, rig2.cfg.rope.length, rig2.cfg.rope.radius)
    assert not res2.untied and res2.status == "force_limit"
    assert res2.separation < 0.65 and rig2.healthy()
    assert res2.peak_tension < rig2.cfg.control.force_limit + 3.0  # stopped promptly, then backed off


def test_rig_json_and_overrides(tmp_path):
    from knotbot.run_robot import apply_overrides, build_rig

    cam = CameraCalibration.from_model(CameraModel.overhead(0.9, 640, 480, 45.0))
    bases = [Pose(t=[-0.45, 0.0, 0.0]), Pose(t=[0.45, 0.0, 0.0])]
    RigCalibration(cam, bases, [LoadCellCalibration(), LoadCellCalibration()]).save(tmp_path / "cal.json")
    (tmp_path / "rig.json").write_text(json.dumps({
        "calibration": "cal.json", "config": {"rope": {"length": 0.6}, "control": {"force_limit": 8.0}},
        "safety": {"hard_force_limit": 20.0}}))
    rig0 = mock_rig()
    drivers = {"arms": rig0.arms, "grippers": rig0.grippers, "load_cells": rig0.load_cells, "camera": rig0.camera}
    rig, cfg = build_rig(tmp_path / "rig.json", drivers, clock=FakeClock())
    assert cfg.rope.length == 0.6 and cfg.control.force_limit == 8.0 and rig.safety.hard_force_limit == 20.0
    with pytest.raises(KeyError):
        apply_overrides(Config(), {"rope": {"lenght": 1.0}})
