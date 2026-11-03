# Knot-Project (`knotbot`)

Software for a two-arm machine that unties a loose overhand knot in a soft 10 mm rope. It uses
one overhead RGB-D camera and a wrist load cell on each arm.

- **Method (clump pulling).** Grab a strand on the knot and pull it outward. If it doesn't budge
  before the force limit, switch to another strand. Confirm "untied" by pulling the two ends
  apart and checking with the camera.
- **Real machine.** `docs/hardware.md`: write four small drivers, calibrate, run
  `python -m knotbot.run_robot`.
- **Simulation (MuJoCo).** A development tool for testing the method: `python -m knotbot.eval.run_trials`.
- **Docs:**
  - `docs/project-brief.md`: the plan
  - `docs/design.md`: design decisions and sim-vs-real gaps
  - `docs/results.md`: measured results

```bash
pip install -e .[test]
```

```bash
MUJOCO_GL=osmesa python -m pytest -q tests/
```
