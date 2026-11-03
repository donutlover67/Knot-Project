"""Physics sanity checks of the simulated rope + arms (SimArmPair on RopeSim)."""

import numpy as np
import pytest

from knotbot.config import Config
from knotbot.hardware.sim_arms import SimArmPair
from knotbot.sim.shapes import crossing_loop, straight
from knotbot.topology.diagram import planar_diagram

G = 9.81


ENGINES = ["pbd", "mujoco"]


def _seg_len(sim):
    """Segment length of whichever rope model is running (they discretise differently)."""
    return sim.rope_length() / (len(sim.rope_centerline()) - 1)


def _cfg(settle=0.5, engine="pbd"):
    cfg = Config()
    cfg.sim.engine = engine
    cfg.workspace.position_noise = 0.0
    cfg.workspace.grasp_miss_prob = 0.0
    cfg.sim.settle_time = settle
    return cfg


def _length(V):
    return float(np.sum(np.linalg.norm(np.diff(V, axis=0), axis=1)))


def _ab_states(V, info):
    """Over strand ('A' or 'B') for each crossing between strand A and strand B."""
    A, B = info["A"], info["B"]
    out = []
    for c in planar_diagram(V).crossings:
        in_a = lambda s: A[0] <= s <= A[1]  # noqa: E731
        in_b = lambda s: B[0] <= s <= B[1]  # noqa: E731
        if in_b(c.over_s) and in_a(c.under_s):
            out.append("B")
        elif in_a(c.over_s) and in_b(c.under_s):
            out.append("A")
    return out


# ------------------------------------------------------------ no pass-through
DRAGS = [
    # (which strand is grasped, drag direction): over strand B dragged across A
    # in several directions, and under strand A dragged under B.
    ("over", (0.0, 1.0)),
    ("over", (-1.0, 0.0)),
    ("under", (0.0, 1.0)),
    ("under", (0.0, -1.0)),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("strand,direction", DRAGS)
def test_no_pass_through_when_dragging(strand, direction, engine):
    cfg = _cfg(engine=engine)
    P, info = crossing_loop(cfg)
    arms = SimArmPair(cfg, P, seed=0)
    sim = arms.sim
    D = cfg.rope.diameter
    assert _ab_states(sim.rope_centerline(), info) == ["B"]
    cx, cy = info["cross_xy"]
    if strand == "over":  # on strand B, 3 cm before the crossing
        g = np.array([cx + 0.03 / np.sqrt(2), cy + 0.03 / np.sqrt(2)])
    else:  # on strand A, 3 cm before the crossing
        g = np.array([cx - 0.03, 0.0])
    arm = 0 if g[0] < 0 else 1
    assert arms.grasp(arm, g).success
    seg = _seg_len(sim)
    s_expected = info["sB_cross"] - 0.03 if strand == "over" else info["sA_cross"] - 0.03
    assert abs((sim.held_segment(arm) + 0.5) * seg - s_expected) <= 1.5 * seg
    p0 = arms.gripper_position(arm)  # held at table height: no lift
    target = p0 + np.r_[0.15 * np.asarray(direction), 0.0]
    min_d = np.inf
    for _ in range(int(0.15 / 0.2 / arms.control_period) + 3):
        arms.step_toward(arm, target, max_speed=0.2)
        V = sim.rope_centerline()
        min_d = min(min_d, sim.min_nonadjacent_distance())
        st = _ab_states(V, info)
        assert "A" not in st, "strand passed through: over/under flipped"
        assert arms.healthy()
    assert min_d >= 0.85 * D, min_d / D
    assert np.linalg.norm(arms.gripper_position(arm)[:2] - target[:2]) < 1e-6


# --------------------------------------------------------------- length / force
@pytest.fixture(scope="module", params=ENGINES)
def straight_arms(request):
    cfg = _cfg(settle=0.3, engine=request.param)
    return cfg, SimArmPair(cfg, straight(cfg), seed=1)


def test_length_preserved_and_lift_force(straight_arms):
    cfg, arms = straight_arms
    sim = arms.sim
    assert _length(sim.rope_centerline()) == pytest.approx(cfg.rope.length, rel=0.02)
    # Grasp near end B, lift 5 cm, hold.
    end_b = sim.rope_centerline()[-1]
    assert arms.grasp(1, end_b[:2] - np.array([0.005, 0.0])).success
    tgt = arms.gripper_position(1) + np.array([0, 0, 0.05])
    for _ in range(60):
        arms.step_toward(1, tgt, 0.05)
    for _ in range(25):
        arms.hold()
    F = arms.true_force(1)
    V = sim.rope_centerline()
    lifted = (V[:, 2] > cfg.rope.radius + 0.003)
    seg_lifted = lifted[:-1] | lifted[1:]
    w = seg_lifted.sum() * _seg_len(sim) * cfg.rope.mass_per_meter * G
    # Rope pulls the gripper down and back toward the rest of the rope (-x).
    assert F[2] < 0 and F[0] < 0
    assert 0.5 * w < -F[2] < 2.0 * w, (F, w)
    assert _length(V) == pytest.approx(cfg.rope.length, rel=0.02)
    # Filtered sensor reading tracks the true force within noise + bias.
    reads = np.array([arms.read_force(1).vector for _ in range(200)])
    assert np.allclose(reads.mean(0), F + arms.force_sensors[1].bias, atol=0.05)
    arms.release(1)
    assert not arms.is_holding(1)
    # Back on the table: nothing floats. A limp rope end can fold back and lie on its own strand
    # (or on two strands piled up), so after it has settled allow two strands' height.
    for _ in range(50):
        arms.hold()
    assert sim.rope_centerline()[:, 2].max() < cfg.rope.radius + 2 * cfg.rope.diameter + 0.005
    assert arms.gripper_position(1)[2] > 0.2  # parked above the work area


@pytest.mark.parametrize("engine", ENGINES)
def test_drag_tension_is_sliding_friction(engine):
    cfg = _cfg(settle=0.3, engine=engine)
    arms = SimArmPair(cfg, straight(cfg, center=(-0.05, 0.0)), seed=2)
    sim = arms.sim
    end_b = sim.rope_centerline()[-1]
    assert arms.grasp(1, end_b[:2] - np.array([0.003, 0.0])).success
    tgt = arms.gripper_position(1) + np.array([0.2, 0.0, 0.0])
    Fs = []
    for k in range(int(0.15 / 0.05 / arms.control_period)):
        arms.step_toward(1, tgt, 0.05)
        if k > 25:
            Fs.append(arms.true_force(1))
    F = np.mean(Fs, axis=0)
    expected = cfg.rope.friction_table * cfg.rope.mass * G
    assert F[0] < 0  # rope pulls the gripper back toward the rope
    assert 0.5 * expected < -F[0] < 2.0 * expected, (F, expected)
    assert _length(sim.rope_centerline()) == pytest.approx(cfg.rope.length, rel=0.02)


@pytest.mark.parametrize("engine", ENGINES)
def test_overpull_slips_without_blowing_up(engine):
    cfg = _cfg(settle=0.3, engine=engine)
    arms = SimArmPair(cfg, straight(cfg), seed=3)
    assert arms.grasp(0, (-0.30, 0.0)).success  # anchor
    assert arms.grasp(1, (-0.05, 0.0)).success
    tgt = arms.gripper_position(1) + np.array([0.5, 0.0, 0.02])
    peak = 0.0
    for _ in range(150):
        arms.step_toward(1, tgt, 0.05)
        peak = max(peak, float(np.linalg.norm(arms.true_force(1))))
        assert arms.healthy()
        if not arms.is_holding(1):
            break
    # The rope between the grippers goes taut and at least one grip slips above the limit.
    # (On the inextensible PBD rope both grippers feel the same tension, so either may slip.)
    assert not (arms.is_holding(0) and arms.is_holding(1))
    slipped = [a for a in (0, 1) if arms.slipped[a]]
    assert slipped and all(np.linalg.norm(arms.slip_force[a]) > cfg.workspace.grip_slip_force for a in slipped)
    # Tension built up before the slip (on the inextensible rope this can happen within one control
    # period, so count the force recorded at the moment of the slip too).
    assert max([peak] + [float(np.linalg.norm(arms.slip_force[a])) for a in slipped]) > 2.0
    assert all(np.linalg.norm(arms.true_force(a)) == 0.0 for a in slipped)
    for _ in range(10):
        arms.hold()
    assert arms.healthy()
    assert np.all(np.isfinite(arms.ground_truth_centerline()))
    assert _length(arms.ground_truth_centerline()) == pytest.approx(cfg.rope.length, rel=0.02)


# ---------------------------------------------------------------- grasping
@pytest.mark.parametrize("engine", ENGINES)
def test_grasp_at_crossing_takes_top_strand_and_failures(engine):
    cfg = _cfg(settle=0.4, engine=engine)
    P, info = crossing_loop(cfg)
    arms = SimArmPair(cfg, P, seed=4)
    sim = arms.sim
    cx, cy = info["cross_xy"]
    assert not arms.grasp(0, (-0.3, 0.35)).success  # empty table
    assert arms.grasp(0, (0.25, 0.0)).reason == "unreachable"
    out = arms.grasp(0, (cx, cy))
    assert out.success
    k = sim.held_segment(0)
    s_mid = (k + 0.5) * _seg_len(sim)
    assert info["B"][0] <= s_mid <= info["B"][1]  # B is the over strand
    assert abs(s_mid - info["sB_cross"]) < 0.03
    assert arms.grasp(0, (cx, cy)).reason == "already holding"
    arms.release(0)
    # Miss probability.
    cfg2 = _cfg(settle=0.0, engine=engine)
    cfg2.workspace.grasp_miss_prob = 1.0
    arms2 = SimArmPair(cfg2, P, seed=5)
    assert arms2.grasp(0, (cx - 0.1, 0.0)).reason == "missed"


def test_capture_frame():
    cfg = _cfg(settle=0.2)
    arms = SimArmPair(cfg, straight(cfg), seed=6)
    f = arms.capture()
    assert f.rgb.dtype == np.uint8 and f.rgb.shape == (cfg.camera.height_px, cfg.camera.width_px, 3)
    assert f.depth.dtype == np.float32
    assert np.allclose(f.ground_truth_centerline, arms.ground_truth_centerline())
    assert f.time == pytest.approx(arms.time)
    # Depth noise ~1 mm, quantised to 1 mm.
    q = f.depth / cfg.camera.depth_quantization
    assert np.allclose(q, np.round(q), atol=1e-3)
    assert abs(float(np.median(f.depth[:40, :40])) - cfg.camera.height) < 0.002
