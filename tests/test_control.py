"""Tests for knotbot.control with a kinematic fake ArmPair (no physics, no simulator)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from knotbot.config import Config, ControlConfig, WorkspaceConfig
from knotbot.control.episode import EpisodeResult, run_episode
from knotbot.control.pull_controller import execute_move
from knotbot.core.types import (CameraModel, ForceSample, GraspSpec, Move, MoveStatus, Observation,
                                SensorFrame)
from knotbot.hardware.base import ArmPair, GraspOutcome
from knotbot.perception.base import Perception
from knotbot.planner.baseline import BaselinePlanner
from knotbot.topology.diagram import planar_diagram

from test_planner import overhand_centerline


# ------------------------------------------------------------ fake arms ----
class FakeArms(ArmPair):
    """Kinematic two-arm stand-in.

    Tension at the pull gripper = k * max(0, xy displacement from its grasp
    point - slack) + Gaussian noise (+ optional spikes); the anchor sees
    `anchor_ratio` of it. Optional slip above a displacement, failing grasps,
    unhealthy state or an exception after some steps.
    """

    def __init__(self, k=50.0, slack=0.05, noise=0.0, seed=0, bias=(0.0, 0.0), anchor_ratio=1.0,
                 slip_at=None, fail_grasp=(), unhealthy_after=None, raise_after=None, spikes=(),
                 workspace=None, control_period=0.02):
        self.workspace = workspace or WorkspaceConfig()
        self.control_period = control_period
        self.k, self.slack, self.noise = k, slack, noise
        self.rng = np.random.default_rng(seed)
        self.bias = [np.array([b, 0.0, 0.0]) for b in bias]
        self.anchor_ratio = anchor_ratio
        self.slip_at, self.fail_grasp = slip_at, set(fail_grasp)
        self.unhealthy_after, self.raise_after = unhealthy_after, raise_after
        self.spikes = set(spikes)  # step indices with a one-sample +20 N spike
        self.pos = [np.array([-0.3, 0.0, 0.2]), np.array([0.3, 0.0, 0.2])]
        self.holding = [False, False]
        self.grasp_xy = [None, None]
        self.calls: list[tuple] = []
        self.n_steps = 0
        self.t = 0.0
        self.pull_arm = None
        self.release_pos = {}

    # helpers
    def _disp(self) -> float:
        a = self.pull_arm
        if a is None or not self.holding[a]:
            return 0.0
        return float(np.linalg.norm(self.pos[a][:2] - self.grasp_xy[a]))

    def _tension(self) -> float:
        t = self.k * max(0.0, self._disp() - self.slack)
        if self.n_steps in self.spikes:
            t += 20.0
        return t + (self.rng.normal(0, self.noise) if self.noise else 0.0)

    # ArmPair API
    def capture(self):
        self.calls.append(("capture",))
        cam = CameraModel.overhead(0.9, 64, 48, 45.0)
        return SensorFrame(rgb=np.zeros((48, 64, 3), np.uint8), depth=np.zeros((48, 64), np.float32), camera=cam)

    def grasp(self, arm, xy, yaw=None, z=None):
        self.calls.append(("grasp", arm))
        xy = np.asarray(xy, float)[:2]
        if not self.can_reach(arm, xy):
            return GraspOutcome(False, "unreachable")
        if arm in self.fail_grasp:
            return GraspOutcome(False, "missed")
        self.pos[arm] = np.array([*xy, 0.005])
        self.holding[arm] = True
        self.grasp_xy[arm] = xy.copy()
        self.pull_arm = arm  # the controller grasps the anchor first, so the last grasp is the puller
        return GraspOutcome(True)

    def _tick(self):
        self.n_steps += 1
        self.t += self.control_period
        if self.raise_after is not None and self.n_steps > self.raise_after:
            raise RuntimeError("driver fault")

    def step_toward(self, arm, target_xyz, max_speed):
        self.calls.append(("step", arm))
        d = np.asarray(target_xyz, float) - self.pos[arm]
        n = np.linalg.norm(d)
        step = max_speed * self.control_period
        self.pos[arm] = self.pos[arm] + (d if n <= step else d / n * step)
        self._tick()
        if self.slip_at is not None and self._disp() > self.slip_at:
            self.holding[arm] = False

    def hold(self):
        self.calls.append(("hold",))
        self._tick()

    def read_force(self, arm):
        if not self.holding[arm]:
            return ForceSample(self.bias[arm].copy(), self.t)
        f = self._tension() * (1.0 if arm == self.pull_arm or self.pull_arm is None else self.anchor_ratio)
        return ForceSample(np.array([f, 0.0, 0.0]) + self.bias[arm], self.t)

    def is_holding(self, arm):
        return self.holding[arm]

    def release(self, arm):
        self.calls.append(("release", arm))
        self.release_pos[arm] = self.pos[arm].copy()
        self.holding[arm] = False
        self.pos[arm] = self.pos[arm] + np.array([0, 0, 0.1])

    def gripper_position(self, arm):
        return self.pos[arm].copy()

    def healthy(self):
        return self.unhealthy_after is None or self.n_steps <= self.unhealthy_after

    # test helpers
    def grasps(self):
        return [c[1] for c in self.calls if c[0] == "grasp"]

    def releases(self):
        return [c[1] for c in self.calls if c[0] == "release"]


def make_move(anchor=True, distance=0.25, lift=0.03, xy=(0.0, 0.0), direction=(1.0, 0.0)):
    return Move(pull=GraspSpec(xy=np.array(xy, float), s=0.5, arm=1), direction=np.array(direction, float),
                distance=distance, lift=lift,
                anchor=GraspSpec(xy=np.array([-0.1, 0.0]), s=0.3, arm=0) if anchor else None,
                speed=0.05, label="test")


FF = ControlConfig(use_force_feedback=True, force_limit=5.0)
NOFF = ControlConfig(use_force_feedback=False, force_limit=5.0)


# ------------------------------------------------------ pull controller ----
@pytest.mark.parametrize("limit", [2.0, 5.0, 20.0])
def test_force_limit_stops_within_two_steps(limit):
    arms = FakeArms(k=50.0, slack=0.05)
    ctrl = replace(FF, force_limit=limit)
    res = execute_move(arms, make_move(distance=0.6 if limit > 10 else 0.25), ctrl)
    assert res.status == MoveStatus.FORCE_LIMIT
    tens = np.array([s.tension for s in res.steps])
    first_over = int(np.argmax(tens > limit))
    assert tens[first_over] > limit
    assert len(res.steps) - 1 - first_over <= 1  # stopped on the 1st or 2nd sample above the limit
    assert res.distance_pulled < res.move.distance
    expected = arms.slack + limit / arms.k
    assert abs(res.distance_pulled - expected) < 0.004
    assert res.peak_tension >= limit
    assert "backed off" in res.notes
    # backed off ~1 cm along -direction before release, at table height
    assert arms.release_pos[1][0] == pytest.approx(res.steps[-1].gripper_pos[0] - 0.01, abs=1e-3)
    assert arms.release_pos[1][2] == pytest.approx(0.005, abs=1e-3)
    assert arms.releases() == [1, 0]  # pull arm first, then anchor


def test_no_force_feedback_pulls_full_distance_and_records_peak():
    arms = FakeArms(k=50.0, slack=0.05)
    res = execute_move(arms, make_move(distance=0.25), NOFF)
    assert res.status == MoveStatus.COMPLETED
    assert res.distance_pulled == pytest.approx(0.25, abs=0.002)
    assert res.peak_tension == pytest.approx(50.0 * (0.25 - 0.05), rel=0.03)
    assert res.peak_tension > NOFF.force_limit
    assert arms.releases() == [1, 0]


def test_completed_when_below_limit_and_lift_logged():
    arms = FakeArms(k=10.0, slack=0.2)
    res = execute_move(arms, make_move(distance=0.2, lift=0.03), FF)
    assert res.status == MoveStatus.COMPLETED
    zs = np.array([s.gripper_pos[2] for s in res.steps])
    assert zs.max() == pytest.approx(0.035, abs=1e-3)  # grasp height + lift
    assert res.peak_tension < FF.force_limit


def test_single_noise_spike_does_not_stop_but_ff_does_with_one_sample_rule():
    arms = FakeArms(k=0.0, spikes={60})
    res = execute_move(arms, make_move(distance=0.1), FF)
    assert res.status == MoveStatus.COMPLETED
    assert res.peak_tension >= 20.0
    arms = FakeArms(k=0.0, spikes={60})
    res = execute_move(arms, make_move(distance=0.1), FF, force_confirm_samples=1)
    assert res.status == MoveStatus.FORCE_LIMIT


def test_noisy_tension_force_limit():
    arms = FakeArms(k=50.0, slack=0.05, noise=0.15, seed=3)
    res = execute_move(arms, make_move(distance=0.3), FF)
    assert res.status == MoveStatus.FORCE_LIMIT
    assert abs(res.distance_pulled - 0.15) < 0.01


def test_tare_removes_load_cell_bias():
    arms = FakeArms(k=0.0, bias=(1.5, -2.0))
    res = execute_move(arms, make_move(distance=0.1), FF)
    assert res.status == MoveStatus.COMPLETED
    assert res.peak_tension < 1e-9
    arms = FakeArms(k=0.0, bias=(6.0, 6.0))
    res = execute_move(arms, make_move(distance=0.1), FF, tare=False)
    assert res.status == MoveStatus.FORCE_LIMIT


def test_slip():
    arms = FakeArms(k=1.0, slip_at=0.05)
    res = execute_move(arms, make_move(distance=0.2), NOFF)
    assert res.status == MoveStatus.SLIP
    assert 0.04 < res.distance_pulled < 0.07
    assert set(arms.releases()) == {0, 1}


def test_unreachable_does_not_touch_rope():
    arms = FakeArms()
    res = execute_move(arms, make_move(xy=(1.2, 0.0)), FF)  # pull arm base at x=0.45, reach 0.6
    assert res.status == MoveStatus.UNREACHABLE
    assert arms.calls == []
    # pull end point only 2 cm reachable -> unreachable
    res = execute_move(arms, make_move(xy=(-0.13, 0.0), direction=(-1, 0), distance=0.3), FF)
    assert res.status == MoveStatus.UNREACHABLE
    assert arms.calls == []
    # anchor unreachable
    m = make_move()
    m.anchor.xy = np.array([0.5, 0.0])  # anchor arm base at x=-0.45
    assert execute_move(arms, m, FF).status == MoveStatus.UNREACHABLE
    assert arms.calls == []


def test_truncated_pull_when_end_partly_reachable():
    arms = FakeArms(k=0.0)
    # pull arm 1 (base x=+0.45, reach 0.6) pulling toward -x from x=-0.05: reachable until x=-0.15
    res = execute_move(arms, make_move(xy=(-0.05, 0.0), direction=(-1, 0), distance=0.3, anchor=False), FF)
    assert res.status == MoveStatus.COMPLETED
    assert "truncated" in res.notes
    assert res.distance_pulled == pytest.approx(0.1, abs=0.003)


def test_grasp_order_anchor_first_and_failures_release():
    arms = FakeArms(k=0.0)
    execute_move(arms, make_move(distance=0.05), FF)
    assert arms.grasps() == [0, 1]
    # anchor grasp fails: pull arm never grasps, anchor still released
    arms = FakeArms(fail_grasp={0})
    res = execute_move(arms, make_move(), FF)
    assert res.status == MoveStatus.GRASP_FAILED
    assert arms.grasps() == [0]
    assert arms.releases() == [0]
    assert not any(c[0] == "step" for c in arms.calls)
    # pull grasp fails: both released, pull arm first
    arms = FakeArms(fail_grasp={1})
    res = execute_move(arms, make_move(), FF)
    assert res.status == MoveStatus.GRASP_FAILED
    assert arms.releases() == [1, 0]
    # no anchor
    arms = FakeArms(k=0.0)
    res = execute_move(arms, make_move(anchor=False, distance=0.05), FF)
    assert res.status == MoveStatus.COMPLETED
    assert arms.grasps() == [1] and arms.releases() == [1]


def test_errors_release_everything():
    arms = FakeArms(unhealthy_after=20)
    res = execute_move(arms, make_move(), FF)
    assert res.status == MoveStatus.ERROR
    assert arms.releases() == [1, 0]
    arms = FakeArms(raise_after=30)
    res = execute_move(arms, make_move(), FF)
    assert res.status == MoveStatus.ERROR
    assert "driver fault" in res.notes
    assert arms.releases() == [1, 0]


def test_step_callback_and_settle():
    seen = []
    arms = FakeArms(k=0.0)
    ctrl = replace(FF, settle_time=0.2)
    res = execute_move(arms, make_move(distance=0.05), ctrl, step_callback=lambda a, i: seen.append(i))
    assert seen == list(range(len(res.steps)))
    # after the last release: settle_time / control_period holds
    last_rel = max(i for i, c in enumerate(arms.calls) if c[0] == "release")
    assert [c[0] for c in arms.calls[last_rel + 1:]] == ["hold"] * 10


def test_lift_clipped_to_max_lift():
    arms = FakeArms(k=0.0)
    res = execute_move(arms, make_move(distance=0.05, lift=0.2), FF)
    assert res.status == MoveStatus.COMPLETED
    assert max(s.gripper_pos[2] for s in res.steps) <= arms.workspace.max_lift + 1e-9


# ---------------------------------------------------------------- episode ----
class ScriptedPerception(Perception):
    name = "scripted"

    def __init__(self, observations):
        self.obs = list(observations)
        self.i = 0

    def perceive(self, frame):
        o = self.obs[min(self.i, len(self.obs) - 1)]
        self.i += 1
        return o


class FixedPlanner:
    def __init__(self, moves):
        self.moves = moves
        self.calls = 0

    def propose(self, obs, history):
        self.calls += 1
        return list(self.moves)


KNOT = Observation(planar_diagram(overhand_centerline()), "oracle")
STRAIGHT = Observation(planar_diagram(np.c_[np.linspace(-0.35, 0.35, 50), np.zeros(50), np.full(50, 0.005)]),
                       "oracle")
INVALID = Observation(STRAIGHT.diagram, "camera", valid=False, notes="lost the rope")


def cfg_with(**ctrl):
    c = Config()
    c.control = replace(c.control, settle_time=0.0, **ctrl)
    return c


def test_episode_done_after_moves_and_on_move():
    arms = FakeArms(k=0.0)
    log = []
    res = run_episode(arms, ScriptedPerception([KNOT, KNOT, STRAIGHT]), FixedPlanner([make_move(distance=0.05)]),
                      cfg_with(), on_move=lambda i, o, r, a: log.append((i, o is KNOT, r.status)))
    assert isinstance(res, EpisodeResult)
    assert res.termination == "done" and res.success
    assert res.n_moves == 2 and len(res.results) == 2 and res.n_observations == 3
    assert log == [(0, True, MoveStatus.COMPLETED), (1, True, MoveStatus.COMPLETED)]


def test_episode_max_moves_and_no_candidates():
    arms = FakeArms(k=0.0)
    res = run_episode(arms, ScriptedPerception([KNOT]), FixedPlanner([make_move(distance=0.05)]), cfg_with(),
                      max_moves=3)
    assert res.termination == "max_moves" and not res.success and res.n_moves == 3
    res = run_episode(arms, ScriptedPerception([KNOT]), FixedPlanner([make_move(distance=0.05)]),
                      cfg_with(max_moves=2))
    assert res.termination == "max_moves" and res.n_moves == 2
    res = run_episode(arms, ScriptedPerception([KNOT]), FixedPlanner([]), cfg_with())
    assert res.termination == "no_candidates" and res.n_moves == 0


def test_episode_custom_is_done():
    arms = FakeArms(k=0.0)
    res = run_episode(arms, ScriptedPerception([KNOT]), FixedPlanner([]), cfg_with(), is_done=lambda o: True)
    assert res.termination == "done" and res.success and res.n_moves == 0


def test_episode_recaptures_invalid_observations():
    arms = FakeArms(k=0.0)
    res = run_episode(arms, ScriptedPerception([INVALID, INVALID, STRAIGHT]), FixedPlanner([]), cfg_with())
    assert res.termination == "done" and res.n_observations == 3
    res = run_episode(arms, ScriptedPerception([INVALID]), FixedPlanner([]), cfg_with())
    assert res.termination == "error" and res.n_observations == 3 and not res.success


def test_episode_skips_unreachable_candidates_without_counting():
    arms = FakeArms(k=0.0)
    moves = [make_move(xy=(1.2, 0.0)), make_move(distance=0.05)]
    res = run_episode(arms, ScriptedPerception([KNOT, STRAIGHT]), FixedPlanner(moves), cfg_with())
    assert res.termination == "done"
    assert [r.status for r in res.results] == [MoveStatus.UNREACHABLE, MoveStatus.COMPLETED]
    assert res.n_moves == 1
    res = run_episode(FakeArms(), ScriptedPerception([KNOT]), FixedPlanner(moves[:1]), cfg_with())
    assert res.termination == "no_candidates"


def test_episode_stops_on_error():
    # persistent fault (arms unhealthy after the move): stop at once
    arms = FakeArms(unhealthy_after=5)
    res = run_episode(arms, ScriptedPerception([KNOT]), FixedPlanner([make_move()]), cfg_with())
    assert res.termination == "error" and res.n_moves == 1
    assert arms.releases() == [1, 0]
    # transient faults (healthy again afterwards): keep going, stop after 3 in a row
    arms = FakeArms(raise_after=5)
    res = run_episode(arms, ScriptedPerception([KNOT]), FixedPlanner([make_move()]), cfg_with())
    assert res.termination == "error" and res.n_moves == 3
    assert all(r.status == MoveStatus.ERROR for r in res.results)


class KnotPerception(Perception):
    """The knot stays until one move completes a full pull of an undo_tuck move."""

    def __init__(self, arms):
        self.arms = arms
        self.solved = False

    def perceive(self, frame):
        return STRAIGHT if self.solved else KNOT


@pytest.mark.parametrize("ff", [True, False])
def test_episode_with_baseline_planner(ff):
    """Same planner, with and without force feedback; force stops lead to different next moves."""
    arms = FakeArms(k=200.0, slack=0.0)  # every pull longer than 2.5 cm exceeds the 5 N limit
    perception = KnotPerception(arms)
    planner = BaselinePlanner(Config())

    def on_move(i, obs, result, a):
        if result.status == MoveStatus.COMPLETED and result.move.label.startswith("undo_tuck"):
            perception.solved = True

    res = run_episode(arms, perception, planner, cfg_with(use_force_feedback=ff), on_move=on_move, max_moves=5)
    if not ff:
        # open loop: the first (best) candidate pulls its full distance
        assert res.termination == "done" and res.n_moves == 1
        assert res.results[0].peak_tension > 5.0
    else:
        # every pull stops at the force limit; each next move must be a different candidate
        assert res.termination == "max_moves" and res.n_moves == 5
        assert all(r.status == MoveStatus.FORCE_LIMIT for r in res.results)
        for i, a in enumerate(res.results):
            for b in res.results[:i]:
                same = (np.linalg.norm(a.move.pull.xy - b.move.pull.xy) <= 0.02
                        and np.dot(a.move.direction, b.move.direction) >= np.cos(np.deg2rad(20)))
                assert not same
            assert a.peak_tension < 5.0 + 200.0 * 0.05 * 0.02 * 2.5  # at most ~2 steps past the limit


class PressingArms(FakeArms):
    """Tension rises when the gripper is lowered below 2 cm (pressing onto a strand)."""

    def _tension(self):
        a = self.pull_arm
        if a is not None and self.holding[a] and self.pos[a][2] < 0.02 and self._disp() > 0.01:
            return 300.0 * (0.02 - self.pos[a][2])
        return 0.0


@pytest.mark.parametrize("ctrl", [FF, NOFF])
def test_lowering_is_force_guarded_in_both_modes(ctrl):
    arms = PressingArms()
    res = execute_move(arms, make_move(distance=0.1, anchor=False), ctrl)
    assert res.status == MoveStatus.COMPLETED
    assert "lowering stopped" in res.notes
    assert res.peak_tension < 3.5
    assert arms.release_pos[1][2] > 0.01
