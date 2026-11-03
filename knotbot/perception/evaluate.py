"""Compare a perceived Observation with the true rope centerline.

Used by the perception tests and by the evaluation code. Pure numpy/scipy.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from knotbot.core.types import Diagram, Observation
from knotbot.topology.diagram import arc_length, planar_diagram


def _resample_fraction(c: np.ndarray, n: int) -> np.ndarray:
    s = arc_length(c)
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, c[:, k]) for k in range(c.shape[1])], axis=1)


def _densify(c: np.ndarray, spacing: float = 0.001) -> np.ndarray:
    s = arc_length(c)
    n = max(int(s[-1] / spacing), 2)
    return _resample_fraction(c, n)


def compare_observation(obs: Observation, true_centerline: np.ndarray,
                        match_radius: float = 0.015) -> dict:
    """Metrics of an observation against the true (N, 3) centerline.

    Returns a dict with:
      valid                   obs.valid
      n_true, n_obs           number of crossings
      crossing_count_correct  n_obs == n_true
      n_matched               crossings matched one-to-one by xy distance < match_radius
      over_under_correct      number of matched crossings with the right strand on top
      over_under_all_correct  every true crossing matched and over/under right
      gauss_code_match        same crossing count and the sequence of (crossing, over/under)
                              passes along the rope equals the truth (orientation-aligned)
      reversed                obs orientation is opposite to the truth
      xy_error_mean           mean xy distance (m) of obs points to the true polyline and of
                              true points to the obs polyline (symmetric, orientation-free)
      xy_error_max            max of the same distances
      xy_error_ordered        mean xy distance at equal arc-length fractions (aligned orientation)
      length_true, length_obs, length_error (obs - true, m), length_error_rel
      topology_correct        valid and crossing_count_correct and over_under_all_correct
    """
    true_c = np.asarray(true_centerline, float)
    true_d = planar_diagram(true_c)
    obs_d: Diagram = obs.diagram
    oc = np.asarray(obs_d.centerline, float)
    out: dict = {"valid": bool(obs.valid), "n_true": len(true_d.crossings), "n_obs": len(obs_d.crossings)}
    out["crossing_count_correct"] = out["n_true"] == out["n_obs"]
    out["length_true"] = true_d.length
    out["length_obs"] = obs_d.length if len(oc) >= 2 else 0.0
    out["length_error"] = out["length_obs"] - out["length_true"]
    out["length_error_rel"] = out["length_error"] / max(out["length_true"], 1e-9)

    if len(oc) < 2 or obs_d.length <= 0:
        out.update(n_matched=0, over_under_correct=0, over_under_all_correct=out["n_true"] == 0,
                   gauss_code_match=False, reversed=False, xy_error_mean=np.inf,
                   xy_error_max=np.inf, xy_error_ordered=np.inf, topology_correct=False)
        return out

    # Orientation: compare resampled sequences in both directions.
    n = 200
    a = _resample_fraction(true_c, n)[:, :2]
    b = _resample_fraction(oc, n)[:, :2]
    e_fwd = np.linalg.norm(a - b, axis=1).mean()
    e_rev = np.linalg.norm(a - b[::-1], axis=1).mean()
    rev = bool(e_rev < e_fwd)
    out["reversed"] = rev
    out["xy_error_ordered"] = float(min(e_fwd, e_rev))

    # Symmetric polyline distance (dense sampling).
    td = _densify(true_c)[:, :2]
    od = _densify(oc)[:, :2]
    d1, _ = cKDTree(td).query(od)
    d2, _ = cKDTree(od).query(td)
    out["xy_error_mean"] = float(0.5 * (d1.mean() + d2.mean()))
    out["xy_error_max"] = float(max(d1.max(), d2.max()))

    # Crossing matching.
    Lt, Lo = true_d.length, obs_d.length

    def obs_frac(s):  # obs arc length -> fraction along the true orientation
        f = s / Lo
        return 1.0 - f if rev else f

    matched = []
    if true_d.crossings and obs_d.crossings:
        P = np.array([c.point for c in true_d.crossings])
        Q = np.array([c.point for c in obs_d.crossings])
        D = np.linalg.norm(P[:, None] - Q[None], axis=2)
        rows, cols = linear_sum_assignment(D)
        matched = [(i, j) for i, j in zip(rows, cols) if D[i, j] < match_radius]
    ou_ok = 0
    for i, j in matched:
        tc, ocx = true_d.crossings[i], obs_d.crossings[j]
        f_over = obs_frac(ocx.over_s)
        # The observed over strand is right if it is nearer (in arc-length
        # fraction) to the true over pass than to the true under pass.
        if abs(f_over - tc.over_s / Lt) < abs(f_over - tc.under_s / Lt):
            ou_ok += 1
    out["n_matched"] = len(matched)
    out["over_under_correct"] = ou_ok
    out["over_under_all_correct"] = (len(matched) == out["n_true"] and ou_ok == out["n_true"])

    # Gauss code: sequence of (true crossing id, over?) along the rope.
    def code_true():
        return [(ci, ov) for _, ci, ov in true_d.passes()]

    def code_obs():
        m = {j: i for i, j in matched}
        seq = []
        for c_idx, c in enumerate(obs_d.crossings):
            for s, ov in ((c.over_s, True), (c.under_s, False)):
                seq.append((obs_frac(s), m.get(c_idx, -1), ov))
        seq.sort()
        return [(ci, ov) for _, ci, ov in seq]

    out["gauss_code_match"] = bool(out["crossing_count_correct"] and code_true() == code_obs())
    out["topology_correct"] = bool(out["valid"] and out["crossing_count_correct"]
                                   and out["over_under_all_correct"])
    return out


def summarize(results: list[dict]) -> dict:
    """Aggregate a list of compare_observation dicts into rates."""
    n = len(results)
    if n == 0:
        return {"n": 0}
    valid = [r for r in results if r["valid"]]
    tot_true = sum(r["n_true"] for r in results)
    return {
        "n": n,
        "valid_rate": len(valid) / n,
        "crossing_count_accuracy": np.mean([r["valid"] and r["crossing_count_correct"] for r in results]),
        "over_under_accuracy": (sum(r["over_under_correct"] for r in results) / tot_true) if tot_true else 1.0,
        "gauss_code_accuracy": np.mean([r["valid"] and r["gauss_code_match"] for r in results]),
        "topology_accuracy": np.mean([r["topology_correct"] for r in results]),
        "xy_error_mean_valid": float(np.mean([r["xy_error_mean"] for r in valid])) if valid else float("nan"),
        "length_error_abs_mean_valid": float(np.mean([abs(r["length_error"]) for r in valid])) if valid else float("nan"),
    }
