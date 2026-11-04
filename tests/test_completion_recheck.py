"""Completion checks remain possible after earlier checks found a tied knot."""

from types import SimpleNamespace

import numpy as np
import pytest

from knotbot.config import Config
from knotbot.control.end_pull import EndPullResult
from knotbot.core.types import GraspSpec, Move, MoveResult, MoveStatus
from knotbot.perception.clump_view import ClumpView
from knotbot.planner.clump import ClumpParams, ClumpPlanner, run_clump_episode


def _episode(monkeypatch, *, status="passed", spots=0, ends=2,
             after_spots=0, enabled=1, max_moves=15, error=None,
             initial=("force_limit", "force_limit", "force_limit")):
    state = {"tests": 0}
    cfg = Config()
    params = ClumpParams(pulls_between_tests=1, max_clear_end_rechecks=enabled)
    planner = ClumpPlanner(cfg, params)
    move = Move(GraspSpec(np.array([0.1, 0.0]), 0.0, 0), np.array([1.0, 0.0]), 0.02)

    def view(*_):
        count = 1 if state["tests"] < 3 else spots
        if state["tests"] >= 4 and status == "passed":
            count = after_spots
        nends = 2 if state["tests"] < 3 else ends
        return ClumpView(points=np.zeros((10, 3)),
                         crossing_spots=[(np.zeros(2), 1e-4)] * count,
                         ends=np.array([[-0.2, 0.0], [0.2, 0.0]])[:nends])

    def test(*_, **__):
        state["tests"] += 1
        if state["tests"] > 3 and error is not None:
            raise error
        result = initial[state["tests"] - 1] if state["tests"] <= 3 else status
        return EndPullResult(result == "passed", result)

    monkeypatch.setattr("knotbot.perception.clump_view.clump_view", view)
    monkeypatch.setattr("knotbot.control.end_pull.end_pull_test", test)
    monkeypatch.setattr("knotbot.control.pull_controller.execute_move",
                        lambda *a, **kw: MoveResult(move, MoveStatus.COMPLETED, distance_pulled=0.02))
    monkeypatch.setattr(planner, "propose", lambda *a: [move])
    monkeypatch.setattr(planner, "expose_end_move", lambda *a: None)
    # No simulator ground-truth interface is available to this controller.
    arms = SimpleNamespace(capture=lambda: None)
    result = run_clump_episode(arms, object(), planner, cfg, max_moves=max_moves)
    return result, state


def test_later_clear_rope_can_be_confirmed_after_three_failed_tests(monkeypatch):
    result, state = _episode(monkeypatch)
    assert result.success and result.termination == "done"
    assert state["tests"] == 4
    assert [t.status for t in result.end_tests] == ["force_limit"] * 3 + ["passed"]


@pytest.mark.parametrize("status", ["force_limit", "slip", "stalled", "error"])
def test_clear_camera_does_not_override_failed_physical_test_or_remove_retry_bound(monkeypatch, status):
    result, state = _episode(monkeypatch, status=status)
    assert not result.success
    assert state["tests"] == 4  # one reserved attempt, never unlimited tightening
    assert result.n_moves <= 15


def test_grasp_miss_does_not_use_up_ordinary_confirmation_budget(monkeypatch):
    result, state = _episode(monkeypatch, enabled=0,
                             initial=("force_limit", "force_limit", "grasp_failed"))
    assert result.success and state["tests"] == 4


def test_grasp_miss_does_not_use_up_reserved_test_but_move_budget_still_applies(monkeypatch):
    result, state = _episode(monkeypatch, status="grasp_failed")
    assert not result.success and result.termination == "max_moves"
    assert state["tests"] > 4 and result.n_moves == 15


def test_camera_must_still_confirm_after_successful_physical_recheck(monkeypatch):
    result, state = _episode(monkeypatch, after_spots=1)
    assert not result.success and state["tests"] == 4
    assert result.end_tests[-1].status == "camera_disagrees"


@pytest.mark.parametrize("kwargs", [{"spots": 1}, {"ends": 1}, {"enabled": 0}, {"max_moves": 5}])
def test_recheck_requires_clear_ends_and_remaining_budgets(monkeypatch, kwargs):
    result, state = _episode(monkeypatch, **kwargs)
    assert not result.success and state["tests"] == 3


def test_recheck_does_not_swallow_hardware_stop(monkeypatch):
    from knotbot.hardware.real import SafetyStop

    with pytest.raises(SafetyStop):
        _episode(monkeypatch, error=SafetyStop("stop during reserved confirmation"))
