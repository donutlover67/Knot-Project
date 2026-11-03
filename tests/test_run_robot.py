"""The robot run command end to end on mock hardware with a synthetic camera frame."""

import json

import numpy as np

from knotbot.config import Config
from knotbot.hardware.mock import MockCamera, mock_rig
from knotbot.perception.synthetic import overhand_curve, render_rope_scene, straight_curve
from knotbot.run_robot import plan_only, run_one_episode, run_trials


def _camera(curve):
    frame = render_rope_scene(curve, Config(), seed=1)
    return MockCamera((frame.rgb, np.nan_to_num(frame.depth)))


def test_plan_only_on_straight_rope_proposes_end_test(tmp_path):
    rig = mock_rig(camera=_camera(straight_curve(3)))
    info = plan_only(rig, rig.cfg, tmp_path / "plan.png")
    assert (tmp_path / "plan.png").exists()
    assert info["ends"] == 2 and info["crossing_spots"] == 0 and info["next"] == "end_pull_test"
    assert all(len(a.commands) == 0 for a in rig.arms)  # nothing moved


def test_plan_only_on_knot_proposes_strand_pull(tmp_path):
    rig = mock_rig(camera=_camera(overhand_curve(2)))
    info = plan_only(rig, rig.cfg, tmp_path / "plan.png")
    assert info["crossing_spots"] >= 3 and info["next"] == "strand_pull" and info["options"] > 0


def test_episode_on_untied_rope_ends_after_end_test(tmp_path):
    rig = mock_rig(camera=_camera(straight_curve(5)))
    rec = run_one_episode(rig, rig.cfg, tmp_path, max_moves=5)
    assert rec["robot_says_untied"] and rec["termination"] == "done"
    log = json.loads((tmp_path / rec["log"].split("/")[-1] / "episode.json").read_text())
    assert log["events"][0]["kind"] == "end_pull_test" and log["events"][0]["status"] == "passed"
    assert log["frames"] >= 1


def test_trial_protocol_writes_csv(tmp_path):
    rig = mock_rig(camera=_camera(straight_curve(7)))
    answers = iter(["", "maybe", "y"])
    rows = run_trials(rig, rig.cfg, tmp_path, n=1, max_moves=5, ask=lambda _prompt: next(answers))
    assert rows[0]["operator_says_untied"] is True and rows[0]["robot_says_untied"] is True
    lines = (tmp_path / "trials.csv").read_text().strip().splitlines()
    assert len(lines) == 2 and lines[0].startswith("trial,")


def test_episode_logs_never_overwrite(tmp_path):
    rig = mock_rig(camera=_camera(straight_curve(5)))
    a = run_one_episode(rig, rig.cfg, tmp_path, max_moves=2)["log"]
    b = run_one_episode(rig, rig.cfg, tmp_path, max_moves=2)["log"]
    assert a != b
