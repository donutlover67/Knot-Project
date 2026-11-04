# Current project brief: physical tight-knot untying

Scope updated November 3, 2026 at the owner's request. This supersedes the original
loose-knot software-stage brief, preserved in
[the historical archive](../historical/loose-knot-mujoco/docs/project-brief.md).

## Physical objective

Two mechanically operated tweezer-like grippers undo a compact, tightened overhand
knot in ONE continuous cord, with both ends free. The knot should remain compact
after it is released on the table. “Ball-like” describes its compact appearance;
it does not mean arbitrary knot types or multiple knots have been solved.

The actual demonstration cord must be measured and recorded. Current software
defaults (0.8 m, 10 mm soft rope) are assumptions, not hardware requirements proven
by experiment. If different cord or jaws are needed, document that choice and
recalibrate rather than transferring simulation thresholds unchanged.

## Next evidence

Record human-operated tweezers untying this target, including failed attempts and
the final full-cord view. See [filming checklist](filming-checklist.md). A successful
human demonstration establishes a candidate manipulation sequence, not robot readiness.

## Progress gates

1. Visible, reproducible human grip/motion sequence on the target knot.
2. Camera can locate the relevant real strands, ends, and grip points.
3. Selected hardware can perform individual grips and movements with measured
   force and repeatability, and appropriate stopping behavior.
4. A complete physical robot attempt, followed by 20 logged trials with human
   assessment of the final cord and inspection for damage.

The physical protocol records cord dimensions, knot preparation, start/end images,
grip misses, interventions, force traces, completion recognition, and failures.
Human judgement and video support the physical outcome; simulation topology is
not physical ground truth. Twenty trials are a first assessment, not a broad
reliability guarantee.

## Evidence boundaries

- `data/trials/`: tight-knot PBD development runs only; reused tuning seeds are
  not held-out validation and do not establish a real-world success rate.
- `historical/`: previous loose-knot/MuJoCo experiments and superseded documents;
  excluded from active evaluation unless a comparison explicitly opts in.
- Loose and straight shapes in generator/vision tests remain useful fixtures.
  The tight-knot generator also starts loose before tightening. These are supporting
  components, not a return to the loose-knot milestone.
- Cable plugs, multiple knot types, learned full-diagram planning, and unrestricted
  tangles remain later work unless the owner changes the scope.
