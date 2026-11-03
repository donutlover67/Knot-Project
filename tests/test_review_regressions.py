"""Regression tests for the independent code review (one or more per finding)."""

import numpy as np
import pytest

from knotbot.config import Config
from knotbot.control.end_pull import end_pull_test
from knotbot.control.pull_controller import execute_move
from knotbot.core.types import GraspSpec, Move
from knotbot.hardware.base import SafetyStop
from knotbot.hardware.calibration import fit_rigid_transform, fit_rotation
from knotbot.hardware.mock import MockCamera, mock_rig
from knotbot.hardware.real import SafetyConfig


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _pull(xy=(-0.1, 0.0), arm=0, distance=0.08, yaw=None, z=None):
    return Move(pull=GraspSpec(np.asarray(xy, float), 0.0, arm, yaw=yaw, z=z), direction=np.array([0.0, 1.0]),
                distance=distance, lift=0.03)


# 1. A hard-limit trip during a strand pull is not swallowed.
def test_safety_stop_during_pull_propagates_and_rig_is_safe():
    holder = {}

    def force():
        rig = holder["rig"]
        lifted = rig.is_holding(0) and rig.gripper_position(0)[2] > 0.02
        return np.array([0.0, 40.0 if lifted else 0.0, 0.0])

    rig = mock_rig(load_force=[force, None])
    holder["rig"] = rig
    with pytest.raises(SafetyStop):
        execute_move(rig, _pull(), rig.cfg.control)
    assert not rig.healthy()
    assert all(g.events[-1] == "open" for g in rig.grippers if g.events)


# 2. Motion timeouts / blocked arms / driver exceptions all trip the rig (grippers open, latched).
def test_blocked_arm_trips_instead_of_hanging():
    rig = mock_rig()
    rig.arms[0].blocked_below_z = 0.04  # something under the gripper
    with pytest.raises(SafetyStop, match="setpoint|did not reach"):
        rig.grasp(0, np.array([-0.1, 0.0]))
    assert not rig.healthy() and rig.arms[0].stopped and rig.grippers[0].events[-1] == "open"


def test_driver_exception_while_holding_trips():
    rig = mock_rig()
    assert rig.grasp(0, np.array([-0.1, 0.0])).success
    rig.arms[0].fail_after = len(rig.arms[0].commands) + 3
    with pytest.raises(SafetyStop, match="command failed"):
        for _ in range(10):
            rig.step_toward(0, np.array([-0.1, 0.1, 0.03]), 0.05)
    assert not rig.healthy() and not rig.is_holding(0) and rig.grippers[0].events[-1] == "open"


def test_load_cell_exception_trips():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] > 5:
            raise OSError("load cell unplugged")
        return np.zeros(3)

    rig = mock_rig(load_force=[flaky, None])
    with pytest.raises(SafetyStop, match="driver error"):
        for _ in range(10):
            rig.hold()
    assert not rig.healthy()


# 3. Release does not press the rope down onto another strand.
def test_release_stops_lowering_on_contact_and_opens():
    holder = {}

    def force():
        rig = holder["rig"]
        z = rig.gripper_position(0)[2]
        return np.array([0.0, 0.0, 4.0 if (rig.is_holding(0) and z < 0.016) else 0.0])

    rig = mock_rig(load_force=[force, None])
    holder["rig"] = rig
    assert rig.grasp(0, np.array([-0.1, 0.0]), z=0.015).success  # strand lying on another strand
    for _ in range(40):
        rig.step_toward(0, np.array([-0.1, 0.0, 0.035]), 0.05)
    rig.release(0)
    assert rig.healthy() and rig.grippers[0].events[-1] == "open"
    lowest = min(c[2] for c in rig.arms[0].commands[-200:])
    assert lowest > 0.012  # never pushed toward the table (5 mm)


# 4. Arm-to-arm separation.
def test_end_pull_refuses_ends_too_close_together():
    rig = mock_rig()
    res = end_pull_test(rig, np.array([[0.0, 0.0], [0.006, 0.0]]), rig.cfg.control, 0.8, 0.005)
    assert res.status == "unsafe" and all(len(a.commands) == 0 for a in rig.arms)


def test_end_pull_avoids_path_over_other_arms_end():
    rig = mock_rig()
    rig.arms[1].pos = rig.calib.arms[1].from_table(np.array([-0.20, -0.20, 0.06]))  # arm 1 left of center
    e_near0, e_far0 = np.array([-0.10, -0.05]), np.array([0.05, 0.12])
    # Preferred assignment (arm 0 -> end nearer its base) would send arm 1 straight over arm 0's end,
    # so the test must swap the assignment.
    res = end_pull_test(rig, np.array([e_near0, e_far0]), rig.cfg.control, 0.8, 0.005)
    assert res.status == "passed"
    assert np.allclose(res.ends[0], e_far0) and np.allclose(res.ends[1], e_near0)


def test_end_pull_refuses_when_no_assignment_is_reachable():
    rig = mock_rig()
    res = end_pull_test(rig, np.array([[0.30, 0.20], [0.35, -0.10]]), rig.cfg.control, 0.8, 0.005)
    assert res.status == "unreachable" and all(len(a.commands) == 0 for a in rig.arms)


def test_step_that_would_hit_other_arm_trips():
    rig = mock_rig()
    target = np.array([0.05, 0.0, 0.05])
    rig.arms[0].pos = rig.calib.arms[0].from_table(target)  # arm 0 working near the table center
    with pytest.raises(SafetyStop, match="within"):
        for _ in range(400):
            rig.step_toward(1, target, 0.1)  # arm 1 driven straight at it
    assert np.linalg.norm(rig.gripper_position(1) - target) >= rig.safety.min_arm_separation - 1e-9


# 5. Lagging and deadbanded servos still complete moves.
@pytest.mark.parametrize("lag,deadband", [(0.7, 0.0), (0.8, 0.0), (0.0, 0.003)])
def test_slow_or_deadbanded_arms_complete_moves(lag, deadband):
    from knotbot.hardware.real import GraspConfig

    rig = mock_rig(grasp=GraspConfig(position_tolerance=0.004))
    for a in rig.arms:
        a.lag, a.deadband = lag, deadband
    res = execute_move(rig, _pull(), rig.cfg.control)
    assert res.status.value == "completed", res.notes
    assert rig.healthy()


# 6. Jaw angle and grasp height reach the drivers (in each arm's own frame).
def test_grasp_yaw_and_height_are_applied():
    rig = mock_rig()
    rig.calib.arms[1].R = _rot_z(np.pi).tolist()  # arm 1's base frame faces the table
    rig.arms[1].pos = rig.calib.arms[1].from_table(np.array([0.40, -0.28, 0.12]))
    assert rig.grasp(1, np.array([0.1, 0.0]), yaw=0.3, z=0.015).success
    assert np.isclose(rig.arms[1].jaw_angles[-1], 0.3 - np.pi)
    assert np.isclose(rig.gripper_position(1)[2], 0.015, atol=2e-3)


# 7./8. End-pull "passed" must be confirmed by the camera; failed tests are limited.
def test_end_pull_pass_needs_camera_confirmation():
    from knotbot.perception.image import CameraPerception
    from knotbot.perception.synthetic import loop_curve, render_rope_scene
    from knotbot.planner.clump import ClumpPlanner, run_clump_episode

    cfg = Config()
    frame = render_rope_scene(loop_curve(2), cfg, seed=2)  # a loop that never goes away (static camera)
    rig = mock_rig(config=cfg, camera=MockCamera((frame.rgb, np.nan_to_num(frame.depth))))
    planner = ClumpPlanner(cfg)
    ep = run_clump_episode(rig, CameraPerception(cfg), planner, cfg, max_moves=12)
    assert not ep.success
    assert ep.end_tests and ep.end_tests[0].status == "camera_disagrees"
    assert len(ep.end_tests) <= planner.p.max_failed_end_tests


# 9. Nothing moves after a latched stop.
def test_no_commands_after_latch():
    rig = mock_rig()
    rig.emergency_stop("test")
    n_cmd = [len(a.commands) for a in rig.arms]
    n_evt = [len(g.events) for g in rig.grippers]
    for call in (lambda: rig.grasp(0, np.array([-0.1, 0.0])), lambda: rig.step_toward(0, np.zeros(3), 0.05),
                 lambda: rig.park(1), rig.hold, rig.capture):
        with pytest.raises(SafetyStop):
            call()
    rig.release(0)  # no-op while latched
    assert [len(a.commands) for a in rig.arms] == n_cmd and [len(g.events) for g in rig.grippers] == n_evt


# 11./12. Reach includes the safety box; arm bases come from the calibration.
def test_reach_uses_box_and_calibrated_bases():
    from knotbot.hardware.calibration import Pose

    rig = mock_rig()
    assert not rig.can_reach(1, np.array([0.465, 0.0, 0.035]))  # outside the box, inside the reach disk
    assert rig.workspace.arm_bases == ((-0.45, 0.0), (0.45, 0.0))
    cal = rig.calib
    cal.arms = [Pose(t=[-0.40, 0.05, 0.0]), Pose(t=[0.42, -0.02, 0.0])]
    rig2 = mock_rig(calibration=cal)
    assert rig2.workspace.arm_bases == ((-0.40, 0.05), (0.42, -0.02))


def test_rope_too_long_for_end_test_is_refused():
    from knotbot.run_robot import check_settings

    rig = mock_rig()
    cfg = Config()
    cfg.rope.length = 1.0
    with pytest.raises(ValueError, match="too long"):
        check_settings(rig, cfg)
    cfg.rope.length = 0.8
    check_settings(rig, cfg)


# 13. Ctrl-C during an episode leaves the rig stopped with grippers open.
def test_keyboard_interrupt_stops_rig(tmp_path):
    from knotbot.run_robot import run_one_episode

    def frame():
        raise KeyboardInterrupt

    rig = mock_rig(camera=MockCamera(frame))
    with pytest.raises(KeyboardInterrupt):
        run_one_episode(rig, rig.cfg, tmp_path, max_moves=2)
    assert not rig.healthy() and all(g.events[-1] == "open" for g in rig.grippers)


# 16. Force settings are validated.
def test_force_limit_must_be_below_hard_limit():
    cfg = Config()
    cfg.control.force_limit = 30.0
    with pytest.raises(ValueError, match="hard limit"):
        mock_rig(config=cfg, safety=SafetyConfig(hard_force_limit=25.0))


def test_no_force_feedback_needs_confirmation():
    from knotbot.run_robot import main

    with pytest.raises(SystemExit):
        main(["--rig", "x.json", "--drivers", "m:f", "--no-force-feedback"])


# 17. Calibration rejects nearly collinear markers; load-cell rotation fit.
def test_nearly_collinear_markers_rejected():
    pts = np.array([[0, 0, 0], [0.1, 0.0005, 0], [0.2, 0, 0], [0.3, 0.0005, 0]], float)
    with pytest.raises(ValueError, match="collinear"):
        fit_rigid_transform(pts, pts)


def test_fit_rotation_recovers_sensor_mounting():
    R = _rot_z(0.4) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
    sensor = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [1, 1, 0]])
    R2, err = fit_rotation(sensor, sensor @ R.T)
    assert np.allclose(R2, R, atol=1e-7) and err < 1e-6
    with pytest.raises(ValueError):
        fit_rotation(np.array([[1.0, 0, 0], [2.0, 0, 0]]), np.array([[1.0, 0, 0], [2.0, 0, 0]]))


# ---------------------------------------------------------------- second review pass
def _knot_camera(seed=2):
    from knotbot.perception.synthetic import overhand_curve, render_rope_scene

    frame = render_rope_scene(overhand_curve(seed), Config(), seed=seed)
    return MockCamera((frame.rgb, np.nan_to_num(frame.depth)))


# N1: Ctrl-C in the middle of a pull stops at once (no cleanup motion).
def test_ctrl_c_mid_pull_stops_without_further_motion():
    holder = {"armed": True}

    def force():
        rig = holder["rig"]
        if holder["armed"] and rig.is_holding(0) and rig.gripper_position(0)[2] > 0.02:
            holder["armed"] = False
            holder["n_at_interrupt"] = [len(a.commands) for a in rig.arms]
            raise KeyboardInterrupt
        return np.zeros(3)

    rig = mock_rig(load_force=[force, None])
    holder["rig"] = rig
    with pytest.raises(KeyboardInterrupt):
        execute_move(rig, _pull(), rig.cfg.control)
    assert [len(a.commands) for a in rig.arms] == holder["n_at_interrupt"]
    assert not rig.healthy() and rig.grippers[0].events[-1] == "open"


# N1 + N3 + finding 1 end to end: the trial protocol prompts, resets, and logs the move that tripped.
def test_trial_protocol_handles_safety_stop_and_logs_the_trip(tmp_path):
    import csv
    import json

    from knotbot.run_robot import run_trials

    holder = {}

    def force_of(arm):
        def force():
            rig = holder["rig"]
            lifted = rig.is_holding(arm) and rig.gripper_position(arm)[2] > 0.02
            return np.array([0.0, 40.0 if lifted and not holder.get("cleared") else 0.0, 0.0])
        return force

    rig = mock_rig(camera=_knot_camera(), load_force=[force_of(0), force_of(1)])
    holder["rig"] = rig
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        if prompt.startswith("SAFETY STOP"):
            holder["cleared"] = True
        return "n" if "untied" in prompt else ""

    rows = run_trials(rig, rig.cfg, tmp_path, n=1, max_moves=2, ask=ask)
    assert any(p.startswith("SAFETY STOP") for p in prompts)
    assert rig.healthy()  # reset after the operator's check
    assert rows[0]["termination"] == "safety_stop"
    log = json.loads((tmp_path / rows[0]["log"].split("/")[-1] / "episode.json").read_text())
    assert log["events"] and log["events"][-1]["kind"] == "strand_pull"
    assert "safety stop" in log["events"][-1]["notes"]
    assert log["events"][-1]["peak_tension"] > rig.cfg.control.force_limit  # last reading before the trip
    assert list(csv.reader((tmp_path / "trials.csv").open()))[1][7] == "safety_stop"


# N2: ends too close together -> drag one end away (untouched tests don't count as failures).
def test_close_ends_get_separated():
    from knotbot.perception.clump_view import ClumpView
    from knotbot.planner.clump import ClumpPlanner

    xs = np.linspace(-0.15, 0.15, 300)
    pts = np.c_[xs, np.zeros_like(xs), np.full_like(xs, 0.010)]
    view = ClumpView(points=pts, ends=np.array([[0.02, 0.0], [-0.03, 0.0]]), rope_radius=0.005)
    m = ClumpPlanner(Config()).separate_ends_move(view)
    assert m is not None and m.label == "separate_ends"
    other = np.array([-0.03, 0.0]) if np.allclose(m.pull.xy, [0.02, 0.0]) else np.array([0.02, 0.0])
    assert float(m.direction @ (m.pull.xy - other)) > 0  # away from the other end


# N5: a servo deadband larger than the position tolerance no longer trips the rig.
def test_deadband_with_default_tolerance_completes():
    rig = mock_rig()
    for a in rig.arms:
        a.deadband = 0.003
    res = execute_move(rig, _pull(), rig.cfg.control)
    assert res.status.value == "completed", res.notes
    assert rig.healthy()


# N6: crossing pull paths are detected.
def test_crossing_paths_detected():
    from knotbot.control.end_pull import _seg_seg_distance

    assert _seg_seg_distance(np.array([0, 0.0]), np.array([1, 1.0]), np.array([0, 1.0]), np.array([1, 0.0])) < 0.03
    assert _seg_seg_distance(np.array([0, 0.0]), np.array([1, 0.0]), np.array([0, 0.5]), np.array([1, 0.5])) > 0.49


# N7: recovery drags respect blocked strands.
def test_drags_respect_blocks():
    from knotbot.perception.clump_view import ClumpView
    from knotbot.planner.clump import Block, ClumpPlanner

    xs = np.linspace(-0.15, 0.15, 300)
    view = ClumpView(points=np.c_[xs, np.zeros_like(xs), np.full_like(xs, 0.010)],
                     ends=np.array([[0.15, 0.0]]), rope_radius=0.005)
    planner = ClumpPlanner(Config())
    assert planner.expose_end_move(view) is not None
    planner.blocks.append(Block(np.array([0.15, 0.0]), None))
    assert planner.expose_end_move(view) is None


# N8: a grasp without a jaw angle still sets a defined wrist angle.
def test_default_jaw_angle_is_commanded():
    rig = mock_rig()
    assert rig.grasp(0, np.array([-0.1, 0.0])).success
    assert np.isclose(rig.arms[0].jaw_angles[-1], rig.gcfg.default_jaw_yaw)


# N9: calibration needs >= 4 well-spread markers.
def test_calibration_needs_enough_spread_markers():
    from knotbot.hardware.calibration import calibrate_arm_base

    three = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0]], float)
    with pytest.raises(ValueError, match="at least 4"):
        calibrate_arm_base(three, three)
    thin = np.array([[0, 0, 0], [0.1, 0.006, 0], [0.2, 0.0, 0], [0.3, 0.006, 0]], float)  # spread ratio ~0.06
    with pytest.raises(ValueError, match="collinear"):
        calibrate_arm_base(thin, thin)


# 19: the clump planner refuses oracle perception.
def test_clump_planner_requires_camera():
    from knotbot.eval.run_trials import TrialSpec, run_trial

    rec = run_trial(TrialSpec(seed=1, perception="oracle", planner="clump", max_moves=1))
    assert rec["status"] == "exception" and "camera" in rec["error"]
