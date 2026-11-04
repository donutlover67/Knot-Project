# Current design: toward tight-knot hardware

The target is a compact tightened overhand knot, not a loose-knot demonstration.
See [scope](project-brief.md), [active results](results.md), and
[hardware integration](hardware.md). The full earlier design narrative, including
the transition from MuJoCo to PBD, is preserved as
[historical design evolution](../historical/design-evolution.md).

## Implemented software

- `config.py`: PBD by default; 0.8 m long, 10 mm soft rope. Physical values are
  uncalibrated assumptions.
- `knots/tighten.py`: create a loose overhand, pull its tails to a simulated target
  tension, ease off, release, and lay it out. The default tight trial preparation
  uses 10 N in simulation; this is not a manual or hardware force prescription.
- `sim/pbd.py`: rope stretch, compliant gripping, and segment contacts. Tests check
  selected force/contact behaviors. Simulation does not prove physical fidelity.
- `perception/clump_view.py`: RGB-D surface points, crossing regions, ends, jaw angle,
  and grip height. Thresholds need validation on the real cord and camera.
- `planner/clump.py`: anchor the knot with one gripper while the other lifts and
  pulls a selected strand. Resistive pulls block candidates; recovery can recenter
  the rope or expose/separate ends.
- `control/end_pull.py`: separate ends under a limit, then require a camera check.
  Robot-confirmed completion must be reported separately from simulator untying.
- `hardware/`: interfaces, calibration, mocked-device tests, software guards, and
  a real-device adapter. Device-specific drivers and physical validation remain.

## Motion limits to check against the video

The main `Move` holds an optional anchor fixed, lifts the moving grip, follows a
straight horizontal pull, then releases. It is not a general curved threading or
grip-handoff planner. A separate feed-slack routine exists but is disabled by default
(`ClumpParams.max_feeds = 0`). Film whatever actually works rather than copying the
current algorithm; extend actions based on the observed requirements.

## Explicit configuration

Use `--planner clump --knot tight` for active simulation. The generic simulation
CLI defaults to `baseline`, while the real-robot runner uses clump planning. PBD is
the default physics engine. Retained MuJoCo and loose-shape tests are historical
comparisons or component checks, not tight-knot hardware qualification.

## Remaining uncertainties

Real grippers have finite jaw size, can capture two strands, slip, or damage the
cord. Force lag, friction, stiffness, calibration, occlusion, and full arm geometry
need physical measurement. Tool-point separation checks do not model all arm links.
The completed mock/simulation tests are not hardware certification.

One camera-only phone video can reveal a manipulation sequence, but cannot provide
calibrated 3D motion or force measurements. The current perception interface requires
registered depth, so ordinary RGB phone footage is not a drop-in robot sensor stream.

## Completion retry budgets

After three ordinary failed end-pull tests, one reserved test is allowed if a later
valid camera view has zero crossing spots and both ends. A grasp miss consumes an
episode move and retry spacing, but not a knot-resistance test allowance. Physical
force/holding checks and the post-pull camera confirmation still decide success;
the overall move/error budgets still apply. See [results](results.md) for the paired
development comparison and remaining missed completion.
