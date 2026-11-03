"""Perception accuracy on settled simulated knots (first frame of an episode).

    python -m knotbot.eval.perception_benchmark --set test --n 100 --out runs/perception_test.json

For each seed: generate a knot, let it settle in the simulator, capture one RGB-D
frame, and compare camera and oracle perception with the true rope.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np  # noqa: E402

from knotbot.eval.run_trials import seed_list  # noqa: E402


def one(seed: int) -> dict:
    from knotbot.config import Config
    from knotbot.hardware.sim_arms import SimArmPair
    from knotbot.knots.generator import generate_overhand
    from knotbot.perception.evaluate import compare_observation
    from knotbot.perception.image import CameraPerception
    from knotbot.perception.oracle import OraclePerception

    cfg = Config()
    gk = generate_overhand(seed, cfg.rope, cfg.workspace)
    arms = SimArmPair(cfg, gk.centerline, seed=seed)
    frame = arms.capture()
    truth = arms.ground_truth_centerline()
    out = {"seed": seed}
    for name, perc in (("camera", CameraPerception(cfg)), ("oracle", OraclePerception(cfg.rope, seed=seed))):
        m = compare_observation(perc.perceive(frame), truth)
        out[name] = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()
                     if isinstance(v, (bool, int, float, np.floating, np.bool_))}
        out[name] = {k: (bool(v) if isinstance(v, np.bool_) else v) for k, v in out[name].items()}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "test"], default="test")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    seeds = seed_list(args.set, args.n, args.start)
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = pool.map(one, seeds)
    with open(args.out, "w") as f:
        json.dump(rows, f)
    for name in ("camera", "oracle"):
        r = [row[name] for row in rows]
        n = len(r)
        valid = sum(x["valid"] for x in r)
        correct = sum(bool(x.get("topology_correct", False)) for x in r)
        wrong_valid = sum(x["valid"] and not x.get("topology_correct", False) for x in r)
        xy = [x["xy_error_mean"] for x in r if x["valid"] and "xy_error_mean" in x]
        print(f"{name}: n={n} valid={valid} fully_correct={correct} valid_but_wrong={wrong_valid} "
              f"mean_xy_error_mm={1000 * np.mean(xy):.2f}")


if __name__ == "__main__":
    main()
