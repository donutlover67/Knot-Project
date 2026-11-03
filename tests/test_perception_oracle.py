"""Oracle perception and the evaluation metrics (no rendering, fast)."""

import numpy as np

from knotbot.config import RopeConfig
from knotbot.core.types import CameraModel, Observation, SensorFrame
from knotbot.perception.evaluate import compare_observation, summarize
from knotbot.perception.oracle import OraclePerception
from knotbot.perception.synthetic import loop_curve, overhand_curve, straight_curve
from knotbot.topology.diagram import planar_diagram


def _frame(centerline):
    cam = CameraModel.overhead(0.9, 64, 48, 45.0)
    return SensorFrame(rgb=np.zeros((48, 64, 3), np.uint8), depth=np.zeros((48, 64), np.float32),
                       camera=cam, ground_truth_centerline=centerline)


def test_synthetic_curves_have_expected_crossings():
    rope = RopeConfig()
    for seed in range(5):
        c = overhand_curve(seed)
        d = planar_diagram(c)
        assert len(d.crossings) == 3
        # alternating over/under along the rope (a real overhand knot)
        overs = [ov for _, _, ov in d.passes()]
        assert all(a != b for a, b in zip(overs, overs[1:]))
        assert abs(d.length - rope.length) < 0.03
        assert c[:, 2].min() >= rope.radius - 1e-9
        assert len(planar_diagram(loop_curve(seed)).crossings) == 1
        assert len(planar_diagram(straight_curve(seed)).crossings) == 0


def test_oracle_topology_and_noise():
    op = OraclePerception(RopeConfig(), noise_xy=0.002, noise_z=0.001, seed=3)
    results, reversed_count = [], 0
    for seed in range(20):
        c = overhand_curve(seed)
        obs = op.perceive(_frame(c))
        assert obs.source == "oracle" and obs.valid
        reversed_count += obs.notes == "reversed"
        m = compare_observation(obs, c)
        assert m["reversed"] == (obs.notes == "reversed")
        results.append(m)
    s = summarize(results)
    assert s["topology_accuracy"] == 1.0
    assert s["gauss_code_accuracy"] == 1.0
    assert 0.0008 < s["xy_error_mean_valid"] < 0.004  # smooth ~2 mm noise
    assert 3 <= reversed_count <= 17  # orientation is randomized


def test_oracle_without_ground_truth_is_invalid():
    f = _frame(None)
    obs = OraclePerception().perceive(f)
    assert not obs.valid and obs.source == "oracle"


def test_compare_observation_metrics():
    c = overhand_curve(7)
    good = Observation(diagram=planar_diagram(c), source="test")
    m = compare_observation(good, c)
    assert m["topology_correct"] and m["gauss_code_match"]
    assert m["xy_error_mean"] < 1e-6 and abs(m["length_error"]) < 1e-9
    # Orientation does not matter.
    m = compare_observation(Observation(diagram=planar_diagram(c[::-1]), source="test"), c)
    assert m["reversed"] and m["topology_correct"] and m["gauss_code_match"]
    # Swap over/under at every crossing (mirror heights): all crossings found, none right.
    flipped = c.copy()
    flipped[:, 2] = c[:, 2].max() + c[:, 2].min() - c[:, 2]
    m = compare_observation(Observation(diagram=planar_diagram(flipped), source="test"), c)
    assert m["crossing_count_correct"] and m["n_matched"] == 3
    assert m["over_under_correct"] == 0 and not m["topology_correct"]
    # A straight observation of a knotted rope: wrong crossing count.
    m = compare_observation(Observation(diagram=planar_diagram(straight_curve(0)), source="test"), c)
    assert not m["crossing_count_correct"] and not m["topology_correct"]
