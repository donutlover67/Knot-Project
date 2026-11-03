# Design Decisions

This file records design decisions and their reasons. Measured numbers are kept in
`docs/results.md`. **Every physical parameter in the simulator is uncalibrated** until it is
measured on the real rope, load cell, camera and arms.

## 1. Decisions from the project owner (after the brief)

| Topic | Decision |
|---|---|
| Camera | Overhead **RGB-D**. The rope (blue) contrasts with the table (light beige). At a crossing the 10 mm rope makes the top strand ~10 mm higher than the one underneath, and this height difference is how over/under is decided. |
| Force | Wrist **load cell** on each arm. Tension limit is configurable (`ControlConfig.force_limit`), starting at **5 N**. Limits from **2 N to 20 N** are tested, because rope-on-rope friction may need more than 5 N. |
| Rope | Soft braided cotton, **0.8 m**, **10 mm** thick, both ends free. Length is a single config value (`RopeConfig.length`) because inexpensive arms have limited reach. |
| Lift | The arms may lift the rope up to **5 cm** (`WorkspaceConfig.max_lift`). |
| Reported numbers | Both versions are reported. **Camera-based perception is the main result**; oracle (true rope position plus noise) is an upper bound only. |
| Simulation targets | Oracle: ≥ 95 % over 200 knots. Camera: ≥ 85 % (the owner's starting judgement, not a standard). Both are measured on **held-out knots that were not used for tuning**. |

## 2. Architecture

```
knotbot/
  config.py        all tunable numbers (rope, table, camera, load cell, workspace, control, sim)
  core/types.py    shared data types; no MuJoCo, no hardware
  topology/        planar diagram, closure, Alexander polynomial, knot core length
  knots/           seeded loose-overhand generator (+ unknotted control shapes)
  sim/             MuJoCo rope, renderer, sensor noise models          (MuJoCo only here)
  hardware/        ArmPair interface; sim_arms.py = simulated arms     (MuJoCo only in sim_arms.py)
  perception/      oracle and camera (RGB-D) perception -> Observation
  control/         force-limited pull controller, episode loop
  planner/         candidate moves + baseline ranking with blocked-move memory
  eval/            trial runner, statistics, visualization
```

**Dependency rule.** `planner`, `control`, `perception` (except the test-only
`perception/synthetic.py`) and `topology` never import MuJoCo. A real robot only needs a
new `ArmPair` subclass. `tests/test_architecture.py` enforces this rule.

**One interface for both perception modes.** Oracle and camera perception both return an
`Observation`: an ordered 3D centerline plus its planar diagram (crossings with over/under).
The planner cannot tell which one produced it.

**Hardware interface at control-period level.** `ArmPair` offers `grasp`, `step_toward`
(one control period), `read_force`, `is_holding`, `release` and `capture`. The force-limited
pull loop runs in `control/`, so the stop rule is identical in simulation and on hardware.

## 3. Simulator

- **MuJoCo 3.17**, `composite type="cable"` with the `mujoco.elasticity.cable` plugin
  (bending and twisting stiffness, straight rest shape: soft rope with little memory).
  No technical reason was found to use another engine.
- The rope is a chain of capsules with **self-collision on**. Contacts between bodies `i` and
  `i+2` are excluded because they only add artificial stiffness at bends. Tests drag one strand
  across another and check that the minimum distance stays near the rope diameter and that
  over/under never flips.
- Solver: CG with an elliptic friction cone at a 2 ms timestep (`implicitfast`, 50 iterations).
  With many table contacts, CG was about 4× faster than Newton.
- Speed: 0.4 ms per physics step with the rope at rest and 1.6–2.1 ms while it slides. One
  episode takes about 20–30 s of wall time.
- Friction: the table geom has `priority=1`, so rope–table contacts use exactly `friction_table`.
  Rope–rope contacts use `friction_rope`. A test checks both values on live contacts.
- The rope is a capsule chain on ball joints, so it **cannot stretch**. Bending and twisting are
  elastic, and with `flat=true` the rest shape is straight (no memory). The contact margin is
  0.5 mm, which raised the worst-case distance between strands during a hard drag from
  0.84·D to 0.94·D.
- A transient soft-contact penetration of up to half a diameter is tolerated. It happens when a
  pinched strand is pressed into another. Anything deeper, NaN, or MuJoCo's bad-acceleration
  warning marks the simulation as unhealthy and ends the episode with an error.
- Grasping: each gripper is a mocap body (hidden from the camera). There is one inactive weld
  per (gripper, segment). A grasp activates the weld at the closest point on the rope. When
  strands overlap, it takes the top strand, as a top-down gripper would. Placement noise is
  3 mm, the miss probability is 3%, and the rope slips out if the weld force exceeds 25 N.
- Load cell: the weld constraint force (checked by sign and size: lifting an end 5 cm gives
  0.11 N against 0.10 N expected, and dragging gives 0.23 N against μmg = 0.235 N). The sensor
  model adds a per-episode bias, a 30 ms first-order lag, 0.15 N noise and 0.02 N quantization.
  The controller zeroes each load cell after grasping.
- Release lowers the held point onto whatever supports it (the table, or the strand underneath)
  so it never pushes one strand through another.
- Headless rendering uses OSMesa (EGL is not available in the container). **Each trial runs in
  a fresh process.** When one process ran several simulations, some renders came back corrupted
  (NaN depth, dark image). This never happened with one simulation per process.

## 4. Sim-to-real gaps (tracked)

| Gap | Effect | How it is handled here |
|---|---|---|
| Cable model vs braided cotton (internal friction, plasticity, flattening) | Loop opening and cinching behaviour | Stiffness and friction sweeps; parameters marked uncalibrated |
| Friction (rope–table, rope–rope) | Decides whether a pull slides or tightens the knot | Sweep in results |
| Ideal weld grasp | Real grippers slip, pinch two strands, or miss | Slip force threshold, placement noise, miss probability |
| Rendered images | No glare, shadows, arm occlusion; depth sensor noise structure differs | Noise, quantization, lighting jitter; grippers parked out of view while capturing |
| Load cell | Bias drift, gripper/arm dynamics, cable drag | Bias, lag, noise, quantization model |
| Arm kinematics | No arm model; only a reach circle per arm | Reach check before every move |

## 5. Knot check (`topology/`)

- **Closure.** An open rope is closed over the top: both ends go straight up and are joined far
  above the rope. In the projection the closing chord is the over strand wherever it crosses the
  rope. A second, under-the-table closure is also computed.
- **Success is strict.** The rope counts as untied only if **both** closures are unknotted. The
  robot's own stop rule uses the same strict test on the perceived rope.
- **Invariant.** The Alexander polynomial comes from the Gauss code: Alexander matrix,
  determinant evaluated at roots of unity, coefficients recovered by FFT, with an exact integer
  fallback. Reidemeister I and simple II moves give a reduced crossing count. Takes about 8 ms on
  200 points.
- **Limitation.** An Alexander polynomial of 1 does not prove the unknot in general.
  Proof-level knot recognition is out of scope; for one overhand knot this check is adequate.
- **Physical cross-check (sim only).** `eval/verify.py` grabs both rope ends and pulls them
  apart. An untied rope becomes straight with 0 crossings; a knotted rope keeps its knot.
- **Knot core length.** The shortest sub-arc of the rope that is still knotted by itself. It is
  0 when untied, shrinks when the knot is pulled tight, and grows when it is loosened. It is
  measured before and after every pull, and every 0.2 s during a pull, to report whether a pull
  tightened the knot.

## 6. Knot generator (`knots/`)

- **Body.** A trefoil curve with one outer lobe cut open; this is exactly an overhand knot.
  One lobe is enlarged into the "eye" that the end passes through.
- **Variation.** Stretch, wobble, mirror image, rotation and position are random. Loop extent is
  8–12 cm, and the knot uses 30–47 cm of rope. Tails are uneven, curved, and each at least 8 cm.
- **Heights.** Over and under alternate along the rope. Each over strand is raised by about
  1.1 diameters at its crossing, with smooth ramps. The minimum 3D distance between
  non-adjacent points is at least 1.05·D. The simulator then lets the shape settle for 1.5 s.
- **Opening.** The clear opening inside the knot is 2.7–5 cm, smaller than the 6–14 cm first
  intended. A trefoil splits its inside into three faces, so a 25–45 cm knot body cannot have a
  bigger hole. The opening can be enlarged through `KnotParams`.
- **Unknotted controls.** A single curl, and a "fake overhand" with one crossing switched.
  These test false positives in the knot check and in perception.
- **Gap from reality.** Hand-tied knots are less regular. The rope keeps twist and curl memory,
  and crossings can sit closer together than the generator allows.

## 7. Perception (`perception/`)

- **Oracle (upper bound only).** The true centerline plus smooth, correlated noise (2 mm in xy,
  1 mm in z, about 4 cm correlation length), with the rope's direction reversed at random.
- **Camera (the main result).**
  1. Rope mask: a brightness-independent blue ratio, combined with height above a table plane
     fitted robustly to the depth image.
  2. Skeletonize, prune spurs, and merge junctions.
  3. A best-first search over branch pairings at the junctions traces one path from end to end.
     It prefers going straight through crossings, using every crossing region the right number of
     times, and a path length close to the known rope length.
  4. Over/under: compare each strand's top height just outside the other strand's footprint.
     The under strand is set to z = r.
  5. Pixel rays are intersected with the plane at centerline height, which removes perspective
     bias.
  6. The observation is marked invalid (with a reason) if the path is more than 2.5% short or
     more than 25% off the rope length.
- **Second tuning round on mid-episode frames** (dev seeds only). Additions:
  - folded "hairpin" strands;
  - two strands running along one band;
  - joining broken pieces with one global matching;
  - an "occlusion" fallback that cuts away low pixels beside a strand lying on top;
  - extra rejection rules, so the camera reports "invalid" rather than give a confident wrong
    answer.

  On mid-episode validation frames the gain was small (43% → 46% fully correct). The real
  limitation is tight knot cores, where strands lie stacked along long stretches.
- **Rough rope points.** `rough_rope_points` returns the rope mask as 3D points with heights,
  with no tracing. Recovery moves use it.
- **Accuracy and failure modes.** See `results.md` for the measured accuracy. The main failure is
  tight knots, where strands touch or stack along a band so the X shape disappears from the
  skeleton.
- **Gaps from reality.** The rope is rendered as smooth matte capsules. Depth noise is
  independent per pixel: no flying pixels, multipath or holes along edges. Arms do not block the
  view. The camera is exactly overhead.

## 8. Moves, controller and baseline planner (`control/`, `planner/`)

**One move** (`core.types.Move`):
1. Optional anchor grasp.
2. Pull grasp, then lift (up to 5 cm).
3. Pull along a table-plane direction for a set distance.
4. Lower and release, pull arm first.

Everything is expressed in table coordinates with an arm index, so no robot model is assumed.

**Force rule (controller).**
- Both load cells are zeroed after grasping.
- The guard uses the larger of the pull-arm and anchor-arm tension.
- When the tension goes over `force_limit` for **2 samples in a row** (this rejects single noise
  spikes and costs one 20 ms period), the pull stops. The gripper backs off 1 cm and releases.
- The planner blocks that move (same kind, grasp within 2 cm, direction within 20°) and
  proposes a different one.
- Without force feedback, the same planner runs, but each pull goes open loop to its full
  distance. Slip and fault detection still apply.
- Lowering the rope is force-guarded in both modes. It stops once tension rises 2 N above its
  minimum during the descent. Before this guard, pressing the held point onto another strand
  caused 8–14 N spikes. It is about placing the rope, not the pull itself.

**Baseline strategy ("undo the last tuck").** These choices were tuned on dev seeds only.
- **Which end.** For each free end, find the last crossing before it. Pull the end whose tail
  passes **under** its last crossing. In a dev experiment on 10–24 seeds, pulling that end loosened
  the knot in 49 of 49 runs, while pulling the "over" end tightened it in nearly every run. In an
  alternating overhand exactly one end has this property.
- **Where to grasp.** On the knot side of that crossing, about 4 cm before it, on the free arc. A
  grasp may sit next to other strands if the target strand is at least 0.5·D higher than they
  are, because the gripper takes the top strand.
- **How to pull.** Away from the crossing (reversed tangent, ±30°, ±60°), lifted 3 cm, for
  1.3 × the tail length + 6 cm, limited by arm reach and the table area. Each pull draws the tail
  back through the loop by about 8 cm, so most knots need 2–4 pulls.
- **No anchor by default.** In simulation:
  - an anchor on the loop near the crossing cinches it and hits the force limit;
  - an anchor on the far side of the knot helped no more than no anchor, and caused contact faults.

  Anchored variants stay in the candidate list at a small extra cost. **Anchoring should be
  re-tested on hardware.** Real grippers have finite size and real friction, so they may behave
  differently.
- **Recenter.** Unanchored pulls drag the knot along. If the knot centroid comes within 10 cm of
  the table-area edge, the knot is first dragged back toward the center.
- **Never give up while crossings remain.** Blocked moves expire after 6 moves; if every candidate
  is blocked, the least-blocked ones are proposed again. Fallbacks, in order: "loosen" (pull a loop
  strand outward) and "spread" (pull the two ends apart). The episode ends only when:
  - the robot's own strict knot check on the perceived rope says the knot is gone;
  - the move budget (12) runs out; or
  - 3 simulation faults happen in a row.
- **Arm choice.** Each arm is limited to a reach disk around its base. The arm whose base lies in
  the pull direction is preferred.

**Recovery when perception is invalid.** Mid-episode, strands often end up stacked or side by
side, and the camera cannot trace the rope. Recapturing a static scene gives the same answer
every time, so the robot changes the scene instead (`planner/recovery.py`):
1. Using only the mask and heights, grasp the highest point (the top strand of the stack).
2. Lift it 4 cm and shift it 3 cm. The direction is away from the stack center and rotates by
   90° on each consecutive attempt.
3. Put it down and look again.

At most 3 recoveries in a row are allowed, and each counts as a move under the same force rule.
On 40 dev seeds (400–439) camera success rose to 31/40, from 18–23/40 on other dev seed sets
without recovery.

**What may differ on hardware:**
- load-cell drift and lag, which may need 3 confirming samples or a lower limit;
- the gripper's size, and whether it can pinch two strands;
- arm tracking lag;
- arm–arm collisions, where the only safeguard is a 3.5 cm keep-out around the anchor;
- real arm kinematics instead of reach disks;
- how real rope slides on a real table.
