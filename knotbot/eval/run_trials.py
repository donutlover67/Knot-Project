"""Run seeded untying trials in simulation and write one JSON record per trial.

Ground truth (the simulator's true rope centerline + the knot check) decides
success. The robot itself stops when *its own perception* says the knot is gone.

Seed sets
---------
* dev  : seeds 0 .. 9_999      -- may be used for tuning
* test : seeds 100_000 + i     -- held out; never used while tuning

Example
-------
    python -m knotbot.eval.run_trials --set test --n 200 --perception camera \
        --ff on off --limits 5 --out runs/main
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np  # noqa: E402

from knotbot.config import Config  # noqa: E402

TEST_SEED_OFFSET = 100_000
CORE_SAMPLE_EVERY = 10  # control periods between knot-core samples during a pull (0.2 s)


def seed_list(which: str, n: int, start: int = 0) -> list[int]:
    base = TEST_SEED_OFFSET if which == "test" else 0
    return [base + start + i for i in range(n)]


@dataclass
class TrialSpec:
    seed: int
    perception: str = "camera"  # "camera" | "oracle"
    force_feedback: bool = True
    force_limit: float = 5.0
    overrides: dict = field(default_factory=dict)  # e.g. {"rope.friction_rope": 0.8}
    record_frames: bool = False  # keep top-view images per move (for visualization)
    max_moves: int | None = None
    planner: str = "baseline"  # "baseline" (trace the knot) | "clump" (pull strands on the clump)
    knot: str = "tight"  # "tight": loose knot pulled tight on its tails, released, laid out | "loose"
    tighten_force: float = 10.0  # N on the tails when making a tight knot
    verify_pull_apart: bool = False  # after the episode, pull both ends apart (sim-only cross-check)


def make_config(spec: TrialSpec) -> Config:
    cfg = Config()
    cfg.control.use_force_feedback = spec.force_feedback
    cfg.control.force_limit = spec.force_limit
    if spec.max_moves is not None:
        cfg.control.max_moves = spec.max_moves
    for key, value in spec.overrides.items():
        section, name = key.split(".")
        if section in ("knot", "planner", "clump"):  # generator / planner parameters, handled in run_trial
            continue
        sub = getattr(cfg, section)
        if not hasattr(sub, name):
            raise KeyError(key)
        setattr(sub, name, value)
    return cfg


def _classify_change(before: dict, after: dict, tol: float = 0.01) -> str:
    if before["knotted"] and not after["knotted"]:
        return "untied"
    if not before["knotted"] and after["knotted"]:
        return "reknotted"
    if not before["knotted"]:
        return "unknotted_already"
    d = after["core"] - before["core"]
    if d < -tol:
        return "tightened"
    if d > tol:
        return "loosened"
    return "unchanged"


def _gt(arms) -> dict:
    from knotbot.topology.check import knot_report

    r = knot_report(arms.ground_truth_centerline())
    # Strict: a rope counts as knotted if EITHER closure (over-the-top or
    # under-the-table) of the open curve is knotted.
    knotted = bool(r.knotted) or tuple(r.alexander_under) != (1,)
    return {"knotted": knotted, "knotted_over": bool(r.knotted), "core": float(r.knot_core_length),
            "crossings": int(r.n_crossings_raw), "type": r.knot_type, "ambiguous": bool(r.ambiguous)}


def run_trial(spec: TrialSpec) -> dict:
    """Run one episode. Returns a JSON-serialisable record (plus frames if requested)."""
    from knotbot.control.episode import run_episode
    from knotbot.hardware.sim_arms import SimArmPair
    from knotbot.knots.generator import generate_overhand
    from knotbot.perception.image import CameraPerception
    from knotbot.perception.oracle import OraclePerception
    from knotbot.planner.baseline import BaselinePlanner
    from knotbot.topology.check import knot_report

    t0 = time.time()
    cfg = make_config(spec)
    rec: dict = {"spec": dataclasses.asdict(spec)}
    try:
        from knotbot.knots.generator import KnotParams

        knot_kw = {k.split(".")[1]: v for k, v in spec.overrides.items() if k.startswith("knot.")}
        params = KnotParams(**knot_kw) if knot_kw else None
        if spec.knot == "tight":
            if cfg.sim.engine != "pbd":
                raise ValueError("tight knots need the PBD rope engine (MuJoCo lets them pass through themselves)")
            from knotbot.knots.tighten import tight_overhand

            start_shape = tight_overhand(spec.seed, cfg, force=spec.tighten_force).centerline
        elif spec.knot == "loose":
            start_shape = generate_overhand(spec.seed, cfg.rope, cfg.workspace, params=params).centerline
        else:
            raise ValueError(f"unknown knot format {spec.knot!r}")
        arms = SimArmPair(cfg, start_shape, seed=spec.seed)
        start = _gt(arms)
        rec["start"] = start
        if not start["knotted"]:
            rec.update(status="invalid_start", success=False, wall_time=time.time() - t0)
            return rec

        if spec.perception == "oracle":
            perception = OraclePerception(cfg.rope, seed=spec.seed)
        else:
            perception = CameraPerception(cfg)
        from knotbot.planner.candidates import PlannerParams

        planner_kw = {k.split(".")[1]: v for k, v in spec.overrides.items() if k.startswith("planner.")}
        planner = BaselinePlanner(cfg, PlannerParams(**planner_kw) if planner_kw else None)

        def is_done(obs) -> bool:
            # The robot's own stop rule, on the PERCEIVED rope: both closures unknotted.
            if not obs.valid:
                return False
            r = knot_report(obs.centerline)
            return (not r.knotted) and tuple(r.alexander_under) == (1,)

        moves: list[dict] = []
        frames: list = []
        state = {"before": start, "core_trace": []}
        if spec.record_frames:
            frames.append({"rgb": arms.sim.render_rgbd()[0], "centerline": arms.ground_truth_centerline()})

        def step_cb(a, k: int) -> None:
            if k % CORE_SAMPLE_EVERY == 0:
                g = _gt(a)
                state["core_trace"].append(g["core"] if g["knotted"] else 0.0)

        def on_move(i: int, obs_before, result, a) -> None:
            after = _gt(a)
            trace = state["core_trace"]
            m = result.move
            moves.append({
                "index": i,
                "label": m.label,
                "status": result.status.value,
                "perception_valid": bool(obs_before.valid) if obs_before is not None else True,
                "perceived_crossings": len(obs_before.diagram.crossings) if obs_before is not None else None,
                "distance_planned": float(m.distance),
                "distance_pulled": float(result.distance_pulled),
                "anchored": m.anchor is not None,
                "lift": float(m.lift),
                "peak_tension": float(result.peak_tension),
                "before": state["before"],
                "after": after,
                "core_min_during": float(min(trace)) if trace else None,
                "core_max_during": float(max(trace)) if trace else None,
                "change": _classify_change(state["before"], after),
            })
            if spec.record_frames:
                frames.append({
                    "rgb": a.sim.render_rgbd()[0],
                    "centerline": a.ground_truth_centerline(),
                    "move": m,
                    "steps": [(s.time, s.tension, s.anchor_tension) for s in result.steps],
                    "status": result.status.value,
                    "obs_centerline": obs_before.centerline if obs_before is not None else None,
                })
            state["before"] = after
            state["core_trace"] = []

        if spec.planner == "clump":
            from knotbot.planner.clump import ClumpPlanner, run_clump_episode

            if spec.perception != "camera":
                raise ValueError("the clump planner works from the camera only (perception='camera')")

            end_tests: list[dict] = []

            def on_end_test(i: int, test, a) -> None:
                after = _gt(a)
                end_tests.append({"index": i, "status": test.status, "untied_by_robot": bool(test.untied),
                                  "separation": float(test.separation), "peak_tension": float(test.peak_tension),
                                  "before": state["before"], "after": after,
                                  "change": _classify_change(state["before"], after)})
                state["before"] = after
                state["core_trace"] = []

            from knotbot.planner.clump import ClumpParams

            clump_kw = {}
            for k, v in spec.overrides.items():
                if k.startswith("clump."):
                    name = k.split(".", 1)[1]
                    default = getattr(ClumpParams(), name)
                    clump_kw[name] = tuple(v) if isinstance(default, tuple) else type(default)(v)
            feeds: list[dict] = []

            def on_feed(i: int, fr, a) -> None:
                after = _gt(a)
                feeds.append({"index": i, "status": fr.status, "pushed": float(fr.pushed),
                              "peak_force": float(fr.peak_force), "before": state["before"], "after": after,
                              "change": _classify_change(state["before"], after)})
                state["before"] = after

            rec["feeds"] = feeds
            ep = run_clump_episode(arms, CameraPerception(cfg), ClumpPlanner(cfg, ClumpParams(**clump_kw)), cfg,
                                   on_feed=on_feed, on_move=on_move,
                                   on_end_test=on_end_test, step_callback=step_cb, max_moves=spec.max_moves)
            rec["end_tests"] = end_tests
        else:
            ep = run_episode(arms, perception, planner, cfg, is_done=is_done, on_move=on_move,
                             step_callback=step_cb)
        final = _gt(arms)
        rec.update(
            status="ok",
            success=bool(not final["knotted"] and arms.healthy()),
            final=final,
            perceived_done=bool(ep.success),
            termination=ep.termination,
            episode_notes=str(ep.notes),
            n_moves=int(ep.n_moves),
            n_results=len(ep.results),
            moves=moves,
            sim_time=float(arms.time),
            healthy=bool(arms.healthy()),
        )
        if spec.verify_pull_apart and arms.healthy():
            from knotbot.eval.verify import pull_apart

            rec["pull_apart"] = pull_apart(arms.sim)
        if spec.record_frames:
            rec["_frames"] = frames
    except Exception as exc:  # record, don't hide
        rec.update(status="exception", success=False, error=f"{type(exc).__name__}: {exc}",
                   traceback=traceback.format_exc(limit=6))
    rec["wall_time"] = time.time() - t0
    return rec


def _worker(spec: TrialSpec) -> dict:
    return run_trial(spec)


def run_many(specs: list[TrialSpec], out_path: Path, workers: int = 4, resume: bool = True) -> list[dict]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    records = []
    if resume and out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            records.append(r)
            done_keys.add(json.dumps(r["spec"], sort_keys=True))
    todo = [s for s in specs if json.dumps(dataclasses.asdict(s), sort_keys=True) not in done_keys]
    print(f"{len(todo)} trials to run ({len(specs) - len(todo)} already in {out_path})", flush=True)
    ctx = mp.get_context("spawn")
    t0 = time.time()
    # One trial per process: reusing a process across simulations corrupted OSMesa renders.
    with ctx.Pool(workers, maxtasksperchild=1) as pool, out_path.open("a") as f:
        for k, rec in enumerate(pool.imap_unordered(_worker, todo), 1):
            rec.pop("_frames", None)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            records.append(rec)
            if k % 10 == 0 or k == len(todo):
                ok = sum(r.get("success", False) for r in records)
                print(f"  {k}/{len(todo)} done, {time.time() - t0:.0f}s, success so far {ok}/{len(records)}",
                      flush=True)
    return records


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["dev", "test"], default="dev")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--perception", nargs="+", default=["camera"], choices=["camera", "oracle"])
    ap.add_argument("--ff", nargs="+", default=["on"], choices=["on", "off"])
    ap.add_argument("--limits", nargs="+", type=float, default=[5.0])
    ap.add_argument("--override", nargs="*", default=[], help="section.name=value, e.g. rope.friction_rope=0.8")
    ap.add_argument("--max-moves", type=int, default=None)
    ap.add_argument("--planner", default="baseline", choices=["baseline", "clump"])
    ap.add_argument("--knot", default="tight", choices=["tight", "loose"])
    ap.add_argument("--tighten-force", type=float, default=10.0)
    ap.add_argument("--verify", action="store_true", help="pull both ends apart after each episode")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    overrides = {}
    for kv in args.override:
        k, v = kv.split("=")
        overrides[k] = [float(x) for x in v.split(",")] if "," in v else float(v)
    specs = []
    for seed in seed_list(args.set, args.n, args.start):
        for p in args.perception:
            for ff in args.ff:
                limits = args.limits if ff == "on" else [args.limits[0]]
                for lim in limits:
                    specs.append(TrialSpec(seed=seed, perception=p, force_feedback=(ff == "on"),
                                           force_limit=lim, overrides=dict(overrides),
                                           max_moves=args.max_moves, verify_pull_apart=args.verify,
                                           planner=args.planner, knot=args.knot,
                                           tighten_force=args.tighten_force))
    out = Path(args.out) / "trials.jsonl"
    meta = {"argv": sys.argv, "n_specs": len(specs), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import subprocess
        meta["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=1))
    run_many(specs, out, workers=args.workers)


if __name__ == "__main__":
    main()
