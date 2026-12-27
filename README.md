# Topological Disentanglement of Deformable Linear Objects

*Force-guided bimanual manipulation, with knot-invariant verification (code package: `knotbot`)*

**Description.** This project studies how a robot can untie a knot it can only see and feel.
A rope is a deformable linear object: its shape has nearly unlimited degrees of freedom, and
its state that matters, knotted or not, is topological rather than geometric. The work
combines three ideas. Knot theory gives the success test: the rope's crossings from an
overhead RGB-D camera form a Gauss code, and a knot counts as removed only when its
Alexander polynomial is trivial. Contact-rich manipulation gives the strategy: two arms
grasp strands of a tight, ball-like knot and pull, and a wrist load cell stops any pull
that exceeds a set tension, so the planner switches to a different strand. A custom
position-based-dynamics rope simulator, in which the rope cannot pass through itself,
serves as the test bench, and a separate hardware layer drives real arms.


Goal: develop a physical machine with two tweezer-like grippers that can untie a
compact, tightened, ball-like knot in a single cord. The first defined knot is a
single overhand knot, with both ends free. Arbitrary multi-knot tangles are not yet
validated or the first hardware target.

**No physical robot success rate has been established.** Active data are PBD
tight-knot development simulations. Older loose-knot MuJoCo experiments are kept
separately under [historical/](historical/README.md) and must not be used as current
performance claims, hardware qualification, or default evaluation data.

## Current path to hardware

1. Film two human-operated tweezers undoing the target tight overhand knot; see
   [filming protocol](docs/filming-checklist.md). Keep failed attempts.
2. Identify the actual grip, hold, loosen, regrip, and release sequence.
3. Validate camera observations and individual motions on the selected hardware.
4. Calibrate grip, force, motion, and rope behavior, then conduct logged physical trials.

The current method uses camera-guided anchored pulls and a separate end-pull plus
camera check for completion. The default physics engine is PBD. MuJoCo's earlier
rope model remains for reproducibility and diagnostics, not hardware qualification.
The local research project `knot-untangler` is separate and is not a dependency of
this controller.

## Run the intended simulation explicitly

```bash
pip install -e ".[test]"
python -m knotbot.eval.run_trials --set dev --n 1 --planner clump --knot tight --perception camera --ff on --limits 5 --max-moves 20 --workers 1 --out runs/tight_clump_dev
```

This is a development command, not a benchmark claim or a force recommendation
for the real cord. Explicit planner selection is required because the simulation
CLI still defaults to the older trace-based `baseline` planner.

```bash
python -m pytest -q tests/
```

Rendering defaults in the test/runner setup target Linux OSMesa. On Windows set
`MUJOCO_GL=glfw` and `PYOPENGL_PLATFORM=win32` before running.

- [Current scope](docs/project-brief.md)
- [Current design and limitations](docs/design.md)
- [Tight-knot development results](docs/results.md)
- [Active data inventory](data/README.md)
- [Hardware integration](docs/hardware.md)
- [Historical archive and provenance](historical/README.md)
