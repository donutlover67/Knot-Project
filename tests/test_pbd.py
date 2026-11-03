"""Physics checks for the PBD rope (the default simulator engine)."""

import numpy as np
import pytest

from knotbot.config import Config
from knotbot.knots.generator import generate_overhand
from knotbot.sim.pbd_simulator import PBDRopeSim, make_sim
from knotbot.topology.check import knot_report
from knotbot.topology.diagram import planar_diagram


def _straight(cfg, y=0.0, x0=-0.3, z=None):
    xs = np.linspace(x0, x0 + cfg.rope.length, 300)
    return np.c_[xs, np.full_like(xs, y), np.full_like(xs, cfg.rope.radius if z is None else z)]


def _move(sim, arm, delta, speed, record=None):
    """Move a gripper by `delta` at `speed`, one control period at a time (like the arm layer)."""
    period = sim.cfg.control.control_period
    n_sub = int(round(period / sim.timestep))
    start = sim.gripper_mocap_position(arm)
    steps = max(1, int(np.ceil(np.linalg.norm(delta) / (speed * period))))
    for k in range(1, steps + 1):
        sim.set_gripper_mocap(arm, start + delta * k / steps)
        for _ in range(n_sub):
            sim.step(1)
            if record is not None:
                record.append(sim.weld_force(arm).copy())


def test_engine_selection():
    cfg = Config()
    assert isinstance(make_sim(cfg, _straight(cfg)), PBDRopeSim)
    cfg.sim.engine = "nope"
    with pytest.raises(ValueError):
        make_sim(cfg, _straight(cfg))


def test_drag_force_matches_friction_and_points_back():
    cfg = Config()
    sim = PBDRopeSim(cfg, _straight(cfg))
    sim.settle(0.3)
    sim.attach(0, 0, 0.0)
    F = []
    _move(sim, 0, np.array([-0.10, 0.0, 0.0]), 0.05, F)
    F = np.array(F)
    steady = F[len(F) // 2:]
    expected = cfg.rope.friction_table * cfg.rope.mass * 9.81
    assert np.median(steady[:, 0]) == pytest.approx(expected, rel=0.25)  # +x: back toward the rope
    # The compliant grip spreads the start of the pull: a short overshoot like static friction
    # breaking loose, then steady sliding. No large spike.
    assert np.abs(F[:, 0]).max() < 3 * expected
    X0 = sim.rope_centerline()
    sim.detach(0)
    sim.settle(1.0)
    assert np.linalg.norm(sim.rope_centerline() - X0, axis=1).max() < 0.002  # no coasting


def test_rope_does_not_stretch_while_dragged_and_overload_shows_as_force():
    cfg = Config()
    sim = PBDRopeSim(cfg, _straight(cfg))
    sim.settle(0.2)
    n = len(sim.rope_centerline())
    sim.attach(0, 0, 0.0)
    _move(sim, 0, np.array([-0.05, 0.05, 0.02]), 0.05)  # drag, lift and turn: tension from friction only
    assert sim.rope_length() == pytest.approx(cfg.rope.length, rel=0.005)
    # Both ends held and pulled apart on a straight rope: the rope cannot give, so the force on the
    # grippers must exceed the slip limit (the arm layer then lets go), not the rope stretch silently.
    sim.attach(1, n - 2, 1.0)
    F = []
    _move(sim, 0, np.array([-0.05, 0.0, 0.0]), 0.05, F)  # grips + rope give about 0.7 N per mm
    assert max(np.linalg.norm(f) for f in F) > cfg.workspace.grip_slip_force


def test_lifted_end_carries_its_weight():
    cfg = Config()
    sim = PBDRopeSim(cfg, _straight(cfg))
    sim.settle(0.2)
    sim.attach(0, 0, 0.0)
    _move(sim, 0, np.array([0.0, 0.0, 0.05]), 0.03)
    sim.settle(0.5)
    fz = sim.weld_force(0)[2]
    V = sim.rope_centerline()
    lifted = np.linalg.norm(np.diff(V, axis=0), axis=1)[V[1:, 2] > cfg.rope.radius + 1e-3].sum()
    weight = cfg.rope.mass_per_meter * lifted * 9.81
    assert fz < 0  # pulls the gripper down
    assert abs(fz) == pytest.approx(weight, rel=0.5, abs=0.02)


@pytest.mark.parametrize("seed", [100003, 3])
def test_tight_overhand_holds_at_50N(seed):
    """Pull both tails outward along themselves until 50 N (twice the grip-slip limit): the knot
    cinches but stays knotted, and strands never pass through each other."""
    cfg = Config()
    sim = PBDRopeSim(cfg, generate_overhand(seed, cfg.rope, cfg.workspace).centerline)
    sim.settle(1.0)
    c = sim.rope_centerline()
    assert knot_report(c).knotted
    n = len(c)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]

    def tail_dir(i):
        k = int(np.argmin(np.abs(s - (0.08 if i == 0 else s[-1] - 0.08))))
        d = c[i, :2] - c[k, :2]
        return d / np.linalg.norm(d)

    sim.attach(0, 0, 0.0)
    sim.attach(1, n - 2, 1.0)
    da, db = tail_dir(0), tail_dir(-1)
    a, b = sim.gripper_mocap_position(0), sim.gripper_mocap_position(1)
    a[2] = b[2] = 0.02
    n_sub = int(round(cfg.control.control_period / sim.timestep))
    f = 0.0
    for _ in range(1500):
        a[:2] += da * 0.02 * cfg.control.control_period
        b[:2] += db * 0.02 * cfg.control.control_period
        sim.set_gripper_mocap(0, a.copy())
        sim.set_gripper_mocap(1, b.copy())
        for _ in range(n_sub):
            sim.step(1)
        f = max(np.linalg.norm(sim.weld_force(0)), np.linalg.norm(sim.weld_force(1)))
        if f > 50:
            break
    assert f > 50, "the knot never jammed"
    r = knot_report(sim.rope_centerline())
    assert r.knotted
    assert r.knot_core_length < 0.2  # tight: the knot now uses little rope
    assert sim.min_nonadjacent_distance() > 0.8 * cfg.rope.diameter
    # the rope stretches as its axial stiffness says: 50 N / EA 2000 N = 2.5%
    assert sim.rope_length() == pytest.approx(cfg.rope.length * (1 + 50.0 / cfg.rope.axial_stiffness), rel=0.01)


def test_strands_cannot_pass_through_each_other():
    """Drag a strand hard across another one, at table height: over/under never flips and the
    strands never overlap by more than 40% of a diameter."""
    cfg = Config()
    r = cfg.rope.radius
    # A hook: straight along x, a half turn, back along x, then down across the first strand.
    a = np.c_[np.linspace(-0.20, 0.10, 200), np.zeros(200), np.full(200, r)]
    th = np.linspace(0, np.pi, 40)
    turn = np.c_[0.10 + 0.05 * np.sin(th), 0.05 - 0.05 * np.cos(th), np.full(40, r)]
    back = np.c_[np.linspace(0.10, -0.05, 60), np.full(60, 0.10), np.full(60, r)]
    down = np.c_[np.full(100, -0.05), np.linspace(0.10, -0.10, 100), np.full(100, r)]
    P = np.r_[a, turn[1:], back[1:], down[1:]]
    over = np.zeros(len(P), bool)
    over[len(a) + len(turn) + len(back) - 3:] = np.abs(P[len(a) + len(turn) + len(back) - 3:, 1]) < 0.015
    P[over, 2] = 3 * r  # the last strand passes over the first
    sim = PBDRopeSim(cfg, P)
    sim.settle(0.5)
    c0 = planar_diagram(sim.rope_centerline()).crossings
    assert len(c0) == 1
    over_first = c0[0].over_s > c0[0].under_s
    split = 0.5 * cfg.rope.length  # strand A is the first half, the dragged strand is near the end

    def original(c):  # the crossing between strand A and the dragged strand (new self-crossings of the
        return min(c.over_s, c.under_s) < split <= max(c.over_s, c.under_s)  # limp tail are allowed)
    n = len(sim.rope_centerline())
    sim.attach(0, n - 2, 1.0)  # the free end of the strand that lies on top
    for _ in range(30):  # drag it 15 cm across at 0.2 m/s, at table height
        _move(sim, 0, np.array([0.005, 0.0, 0.0]), 0.2)
        d = planar_diagram(sim.rope_centerline())
        for c in d.crossings:
            if original(c):
                assert (c.over_s > c.under_s) == over_first
        assert sim.min_nonadjacent_distance() > 0.6 * cfg.rope.diameter


def test_camera_render_matches_camera_model():
    cfg = Config()
    sim = PBDRopeSim(cfg, _straight(cfg, y=0.05))
    sim.settle(0.2)
    rgb, depth = sim.render_rgbd()
    cam = sim.camera_model()
    V = sim.rope_centerline()[5:-5:5]
    uv, _ = cam.project(V + np.array([0, 0, cfg.rope.radius]))
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    px = rgb[v, u].astype(int)
    assert np.all(px[:, 2] > px[:, 0] + 40)  # blue rope where the model says it is
    top = cfg.camera.height - (V[:, 2] + cfg.rope.radius)
    assert np.allclose(depth[v, u], top, atol=0.003)
    sim.close()
