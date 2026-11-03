"""Run the untying routine on the real machine.

    python -m knotbot.run_robot --rig rig.json --drivers mypkg.mydrivers:make_drivers --log-dir logs/ \
        [--plan-only] [--trials 20] [--no-force-feedback] [--force-limit 5] [--max-moves 20]

* `--rig` points to a JSON file:

      {"calibration": "calibration.json",          # RigCalibration.save() output
       "config": {"rope": {"length": 0.8}, ...},   # optional overrides of knotbot.config.Config
       "safety": {"hard_force_limit": 25.0, ...},  # optional SafetyConfig overrides
       "grasp":  {"approach_height": 0.06, ...}}   # optional GraspConfig overrides

* `--drivers` names a function returning
  {"arms": [ArmDriver, ArmDriver], "grippers": [...], "load_cells": [...], "camera": RGBDCameraDriver}.
* `--plan-only`: capture, perceive and plan, save an annotated picture, and move nothing.
  Use this first, to check the camera calibration and what the robot would do.
* `--trials N`: run N episodes. Before each, the operator lays out a knot and
  presses Enter; after each, the operator records whether the rope is really
  untied. Results go to <log-dir>/trials.csv. This is the physical test protocol.

Every episode writes <log-dir>/<timestamp>/: the frame before each action (npz),
and episode.json with every move, its force trace and the outcome.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib
import json
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from knotbot.config import Config


def apply_overrides(obj, overrides: dict, where: str = "config"):
    """Set dataclass fields from a nested dict, rejecting unknown keys."""
    for key, value in overrides.items():
        if not hasattr(obj, key):
            raise KeyError(f"unknown setting {where}.{key}")
        cur = getattr(obj, key)
        if dataclasses.is_dataclass(cur) and isinstance(value, dict):
            apply_overrides(cur, value, f"{where}.{key}")
        else:
            setattr(obj, key, tuple(value) if isinstance(cur, tuple) else value)
    return obj


def load_drivers(spec: str) -> dict:
    module, _, func = spec.partition(":")
    if not func:
        raise ValueError("--drivers must look like 'package.module:function'")
    drivers = getattr(importlib.import_module(module), func)()
    for k in ("arms", "grippers", "load_cells", "camera"):
        if k not in drivers:
            raise KeyError(f"driver factory must return '{k}'")
    return drivers


def build_rig(rig_path: str | Path, drivers: dict, clock=None):
    from knotbot.hardware.calibration import RigCalibration
    from knotbot.hardware.real import GraspConfig, RealArmPair, SafetyConfig

    rig_path = Path(rig_path)
    spec = json.loads(rig_path.read_text())
    calib_path = Path(spec["calibration"])
    if not calib_path.is_absolute():
        calib_path = rig_path.parent / calib_path
    cfg = apply_overrides(Config(), spec.get("config", {}))
    safety = apply_overrides(SafetyConfig(), spec.get("safety", {}), "safety")
    grasp = apply_overrides(GraspConfig(), spec.get("grasp", {}), "grasp")
    rig = RealArmPair(cfg, RigCalibration.load(calib_path), drivers["arms"], drivers["grippers"],
                      drivers["load_cells"], drivers["camera"], safety=safety, grasp=grasp, clock=clock)
    cfg.workspace.arm_bases = rig.workspace.arm_bases  # the planner must use the calibrated bases too
    check_settings(rig, cfg)
    return rig, cfg


def check_settings(rig, cfg: Config) -> None:
    """Refuse settings the rig cannot run safely or meaningfully."""
    from knotbot.control.end_pull import _goals
    from knotbot.planner.clump import ClumpParams

    p = ClumpParams()
    hard = rig.safety.hard_force_limit
    for name, value in (("control.force_limit", cfg.control.force_limit), ("end-test force limit", p.end_test_force_limit)):
        if not 0 < value < hard:
            raise ValueError(f"{name} = {value} N must be > 0 and below the hard limit {hard} N")
    z = cfg.rope.radius + min(0.03, cfg.workspace.max_lift)
    g0, g1 = _goals(rig, 0.5 * p.end_test_fraction * cfg.rope.length, z)
    if not (rig.can_reach(0, g0) and rig.can_reach(1, g1)):
        raise ValueError(f"rope length {cfg.rope.length} m is too long for the end-pull test in this workspace "
                         "(its goals are outside the arms' reach or the safety box)")


def _move_record(i: int, result) -> dict:
    m = result.move
    return {"index": i, "kind": "strand_pull", "label": m.label, "arm": m.pull.arm,
            "grasp_xy": np.asarray(m.pull.xy).tolist(), "direction": np.asarray(m.direction).tolist(),
            "distance_planned": m.distance, "lift": m.lift, "status": result.status.value,
            "distance_pulled": result.distance_pulled, "peak_tension": result.peak_tension,
            "force_trace": [[s.time, s.tension, s.anchor_tension] for s in result.steps], "notes": result.notes}


def _end_test_record(i: int, test) -> dict:
    return {"index": i, "kind": "end_pull_test", "status": test.status, "untied": test.untied,
            "separation": test.separation, "peak_tension": test.peak_tension,
            "ends": None if test.ends is None else np.asarray(test.ends).tolist(), "force_trace": test.tensions}


def run_one_episode(rig, cfg: Config, log_dir: Path, max_moves: Optional[int] = None) -> dict:
    """One untying attempt with full logging. Returns the episode record."""
    from knotbot.hardware.real import SafetyStop
    from knotbot.perception.image import CameraPerception
    from knotbot.planner.clump import ClumpPlanner, run_clump_episode

    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    k = 0
    while True:  # never overwrite an earlier episode started in the same second
        ep_dir = log_dir / (stamp if k == 0 else f"{stamp}-{k}")
        try:
            ep_dir.mkdir()
            break
        except FileExistsError:
            k += 1
    events: list[dict] = []
    frame_count = [0]
    orig_capture = rig.capture

    def capture_and_save():
        frame = orig_capture()
        np.savez_compressed(ep_dir / f"frame_{frame_count[0]:03d}.npz", rgb=frame.rgb, depth=frame.depth,
                            time=frame.time)
        frame_count[0] += 1
        return frame

    rig.capture = capture_and_save
    record = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "force_feedback": cfg.control.use_force_feedback,
              "force_limit": cfg.control.force_limit}
    try:
        for arm in (0, 1):
            rig.park(arm)
        ep = run_clump_episode(rig, CameraPerception(cfg), ClumpPlanner(cfg), cfg,
                               on_move=lambda i, _obs, r, _a: events.append(_move_record(i, r)),
                               on_end_test=lambda i, t, _a: events.append(_end_test_record(i, t)),
                               max_moves=max_moves)
        record.update(robot_says_untied=ep.success, termination=ep.termination, n_moves=ep.n_moves,
                      notes=ep.notes)
    except SafetyStop as exc:
        record.update(robot_says_untied=False, termination="safety_stop", notes=str(exc))
    except BaseException as exc:  # Ctrl-C, driver bug, ...: make the rig safe, keep the log, re-raise
        rig.emergency_stop(f"episode aborted: {type(exc).__name__}: {exc}")
        record.update(robot_says_untied=False, termination="aborted", notes=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        rig.capture = orig_capture
        record["events"] = events
        record["frames"] = frame_count[0]
        (ep_dir / "episode.json").write_text(json.dumps(record, indent=1))
    record["log"] = str(ep_dir)
    return record


def plan_only(rig, cfg: Config, out_png: Path) -> dict:
    """Capture, perceive, plan; save an annotated picture. No motion."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from knotbot.perception.clump_view import clump_view
    from knotbot.perception.image import CameraPerception
    from knotbot.planner.clump import ClumpPlanner

    frame = rig.capture()
    view = clump_view(CameraPerception(cfg), frame)
    planner = ClumpPlanner(cfg)
    moves = planner.propose(view, []) if view.valid else []
    would_test = planner.wants_end_test(view)
    cam = frame.camera
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(frame.rgb)
    for xy, _area in view.crossing_spots:
        u = cam.project(np.r_[xy, 0.0][None])[0][0]
        ax.plot(*u, "rx", ms=12, mew=2)
    for e in view.ends:
        u = cam.project(np.r_[e, 0.0][None])[0][0]
        ax.plot(*u, "go", ms=10, mfc="none", mew=2)
    for k, m in enumerate(moves[:3]):
        a = cam.project(np.r_[m.pull.xy, 0.0][None])[0][0]
        b = cam.project(np.r_[np.asarray(m.pull.xy) + np.asarray(m.direction) * m.distance, 0.0][None])[0][0]
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=2.5 - 0.7 * k, color="orange"))
    ax.set_title(f"{view.n_crossings} crossing spots (x), {len(view.ends)} ends (o); "
                 + ("next: end-pull test" if would_test else f"next: pull strand ({len(moves)} options)"))
    ax.axis("off")
    fig.savefig(out_png, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return {"crossing_spots": view.n_crossings, "ends": len(view.ends), "options": len(moves),
            "next": "end_pull_test" if would_test else "strand_pull", "image": str(out_png)}


def run_trials(rig, cfg: Config, log_dir: Path, n: int, max_moves: Optional[int],
               ask: Callable[[str], str] = input) -> list[dict]:
    """Physical test protocol: operator sets up each knot and judges each result."""
    log_dir.mkdir(parents=True, exist_ok=True)
    out = log_dir / "trials.csv"
    new = not out.exists()
    rows = []
    with out.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["trial", "started", "force_feedback", "force_limit", "robot_says_untied",
                        "operator_says_untied", "n_moves", "termination", "log"])
        for k in range(n):
            ask(f"Trial {k + 1}/{n}: lay out a loose overhand knot, clear the table, press Enter.")
            rec = run_one_episode(rig, cfg, log_dir, max_moves)
            if rec["termination"] == "safety_stop":
                ask(f"SAFETY STOP: {rec['notes']}. Check the rig, then press Enter to continue.")
                rig.reset_safety()
            verdict = ""
            while verdict not in ("y", "n"):
                verdict = ask("Is the rope untied? Pull the ends apart by hand to check. [y/n] ").strip().lower()
            row = [k + 1, rec["started"], cfg.control.use_force_feedback, cfg.control.force_limit,
                   rec["robot_says_untied"], verdict == "y", rec.get("n_moves", ""), rec["termination"], rec["log"]]
            w.writerow(row)
            f.flush()
            rows.append(dict(zip(["trial", "started", "force_feedback", "force_limit", "robot_says_untied",
                                  "operator_says_untied", "n_moves", "termination", "log"], row)))
    ok = sum(r["operator_says_untied"] for r in rows)
    print(f"{ok}/{len(rows)} untied (operator judgement). Log: {out}")
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rig", required=True)
    ap.add_argument("--drivers", required=True)
    ap.add_argument("--log-dir", default="robot_logs")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--no-force-feedback", action="store_true",
                    help="open-loop pulls (comparison only); needs --allow-no-force-feedback")
    ap.add_argument("--allow-no-force-feedback", action="store_true",
                    help="confirm that only the hard safety limit will protect the rig")
    ap.add_argument("--force-limit", type=float, default=None)
    ap.add_argument("--max-moves", type=int, default=20)
    args = ap.parse_args(argv)

    if args.no_force_feedback and not args.allow_no_force_feedback:
        ap.error("--no-force-feedback removes the soft force limit; add --allow-no-force-feedback to confirm")
    rig, cfg = build_rig(args.rig, load_drivers(args.drivers))
    if args.no_force_feedback:
        cfg.control.use_force_feedback = False
    if args.force_limit is not None:
        cfg.control.force_limit = args.force_limit
    check_settings(rig, cfg)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.plan_only:
            print(json.dumps(plan_only(rig, cfg, log_dir / "plan.png"), indent=1))
            return
        run_trials(rig, cfg, log_dir, args.trials, args.max_moves)
    except BaseException as exc:
        rig.emergency_stop(f"run aborted: {type(exc).__name__}")
        raise


if __name__ == "__main__":
    main()
