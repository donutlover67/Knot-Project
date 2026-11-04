# Project Brief: Knot-Untying Machine, Software Stage 1

Status: **approved; implemented.** This was the plan before building. For what was built, see
`docs/design.md`, `docs/hardware.md` and `docs/results.md`. The owner later chose the clump-pulling
method (design §9).

---

## 1. Goal and first target

**Long-term goal.** A physical machine that looks at a knotted rope and untangles it. Later stages move to tighter knots, thinner rope, and finally a real charger cable.

**First hardware target (what this software stage prepares for):**

| Item | Target |
|---|---|
| Object | Thick, soft rope with **one loose overhand knot**, lying flat on a table |
| Sensing | One overhead camera; force feedback while pulling |
| Actuation | Two inexpensive robot arms with grippers |
| Success | The rope has no remaining knot. Measured over **20 physical trials** |

**What this software stage is for.** It produces an untying method (perception → move choice → force-controlled pull) and the evidence to decide whether that method is ready to try on hardware. The simulator is a test bench for the method. It does not show that the machine will work, and every result will say what the simulator leaves out.

**Design rules taken from the request:**
- The camera view chooses which crossing to work on and which way to pull.
- Force feedback controls every pull. If tension goes over a set limit, the pull stops and the planner picks a different move.
- Reliability comes before efficiency. Reducing the move count is a later goal.
- The planning code does not depend on any particular robot. Hardware-specific code sits behind an interface.

---

## 2. What this stage will build (after approval)

1. **Rope simulator** in Python on **MuJoCo**. MuJoCo installs cleanly here (`mujoco` 3.17 via pip). It has a built-in elastic cable model with bending and twisting stiffness, robust contacts, and an offscreen renderer for camera images. I found no technical reason to use anything else. The rope is a chain of capsules with **self-collision turned on**, so it cannot pass through itself. Tests will check this.
2. **Move definition**: one move is *grasp → pull → release*, carried out by two grippers. Usually one gripper holds an anchor point and the other pulls.
3. **Loose overhand knot generator** with randomized position, orientation, loop size, tail lengths, handedness and small shape noise. Each generated knot is let settle under gravity and then checked to confirm it really is knotted.
4. **Knot-removed check** that uses the rope's 3D centerline (ground truth). A second check uses only what the camera sees, which is the check the real machine will have.
5. **Simulated sensors**: overhead camera images (RGB, plus depth if you approve it, see Q1) and force readings at the grippers, with noise, bias, filtering lag and quantization similar to cheap hardware.
6. **Baseline solver** that reports success rate and number of moves. It runs **with and without force feedback** on the same random seeds so the two results can be compared directly.
7. **Automated tests** (pytest) and a **per-move visualization**: before and after images with the grasp points, pull vector and force trace drawn on, saved as PNG/GIF.
8. **Docs**: `docs/design.md` records design decisions. `docs/results.md` records only results that were actually run, with the command, seeds and commit hash.

Not part of this stage: tight or complex tangles, charger cables, real hardware drivers or purchases, formal knot-theory proofs, touch-only control.

---

## 3. Assumptions

Each of these is a default I will use unless you change it. The questions in section 5 cover the ones that matter most.

**Rope and scene**
- Rope is about **1.0 m long and 10–12 mm in diameter**, soft (cotton or braided), and has little memory. Simulated as roughly 60–80 capsule segments.
- **Both ends are free.** Nothing is fixed to the table.
- The table is flat, matte and a single color that contrasts with the rope. The rope does not leave the table or go out of camera view.
- "Loose" means each crossing in the knot has a gap of at least about one rope diameter, and a gripper can reach in without catching a second strand.

**Robots**
- Two arms with parallel-jaw grippers that move in the table plane and lift a few centimeters (roughly 2.5D motion). No dexterous re-grasping.
- Arm positioning error is ±5 mm, and the simulator will add this.
- A grasp in simulation is an idealized weld to one rope segment, which can **slip** when pulling force exceeds a grip-force threshold. Real grippers can also pinch two strands. That is modeled only as a failure probability.

**Sensing**
- The overhead camera is fixed and calibrated to the table plane (a known homography). Resolution is around 640×480.
- Force is measured as **tension along the pull direction** at each gripper, either from a wrist load cell or estimated from motor current. Noise is around ±0.3 N with about 50 ms lag.

**Success criterion**
- The ground-truth check closes the open rope by joining its two ends through a large arc far outside the rope. It then computes the knot type from the 3D centerline crossings: a planar diagram, simplified with Reidemeister moves, plus the Alexander polynomial and the crossing count after simplification. "Unknotted" means the simplified diagram has **zero essential crossings**. This is enough to tell an overhand knot from no knot. It is not a proof method for general knots, which you have put out of scope.
- A trial **fails** if the rope is still knotted after a move budget (default 10 moves), if the knot gets tighter than a threshold, if the rope leaves the workspace, or if the simulation becomes unstable.

---

## 4. Proposed architecture and test plan

### 4.1 Package layout

```
knotbot/
  core/          # Plain data types shared by every module (no MuJoCo, no hardware)
    types.py     #   RopeState, Observation, Crossing, Move, MoveResult, ForceTrace
  sim/           # MuJoCo-only code
    rope_model.py    # MJCF generation: cable, table, two mocap grippers
    simulator.py     # step, reset, settle, get rope centerline, stability checks
    sensors.py       # camera render (RGB/D), force readout + noise model
  knots/
    generator.py     # seeded loose overhand knot initial shapes
  topology/
    diagram.py       # 3D centerline -> planar diagram (crossings, over/under)
    invariants.py    # closure, Reidemeister simplification, Alexander polynomial
    check.py         # is_knotted(centerline) -> bool + details
  perception/
    base.py          # Perception interface: Observation from sensor data
    oracle.py        # projects sim state + realistic noise/dropout (upper bound)
    image.py         # rope mask -> skeleton -> crossings; depth/shading for over/under
  hardware/
    base.py          # ArmPair interface: execute(Move, ForceLimit) -> MoveResult
    sim_arms.py      # implementation that drives knotbot.sim
    # (later: real_arms_<vendor>.py, which needs no planner changes)
  control/
    pull_controller.py  # incremental pull loop: step, read force, stop at limit
  planner/
    candidates.py    # list candidate moves from an Observation
    baseline.py      # choose and rank moves, re-plan after a force-limit stop
  eval/
    run_trials.py    # N seeded trials, FF on/off, writes JSON + summary
    viz.py           # per-move images/GIFs with grasp, pull vector, force plot
tests/
docs/  project-brief.md  design.md  results.md
```

**Dependency rule:** `planner`, `control`, `perception` and `topology` import only `core`. They never import `mujoco`. Only `sim` and `hardware/sim_arms.py` touch the physics engine. A test will enforce this, so a real robot can later replace `hardware/sim_arms.py` without any planner changes.

### 4.2 One move (hardware-agnostic)

```
Move:
  anchor: GraspSpec | None   # where the holding gripper pins the rope (table x, y)
  pull:   GraspSpec          # where the pulling gripper grasps
  direction: unit vector in the table plane (+ optional small lift)
  max_distance: meters
  force_limit: newtons        # tension that stops the pull
  speed: m/s
MoveResult:
  status: completed | force_limit_stop | grasp_slip | grasp_miss | unstable
  distance_pulled, force_trace, before/after Observations
```

### 4.3 Control loop

1. Observe with the camera and run perception, which gives the rope centerline and crossings with over/under.
2. If the observation shows no knot, stop and run the ground-truth check.
3. The planner ranks candidate moves. The baseline focuses on the overhand knot: find the crossing closest to a free end along the rope, grasp the tail just past that crossing, anchor the strand that passes over it, and pull the tail back along the path it took through the loop. In effect, the move undoes the last tuck.
4. The pull controller moves in small steps of a few millimeters. If filtered tension goes over `force_limit`, it stops, releases, marks that (crossing, direction) as blocked, and the planner picks the next candidate. Candidates include a different direction, a different grasp point, or loosening the loop first.
5. Repeat until unknotted or the move budget runs out.

**Without force feedback** (comparison condition): the same planner, but each pull runs open-loop to `max_distance`. With a tension limit, a pull can stop before it cinches the knot. Open-loop pulls are expected to tighten the knot or slip more often. How much they do depends heavily on how slip and friction are modeled, and `results.md` will say so.

### 4.4 Where simulation may differ from reality

These will be tracked in `design.md`. Where possible, each will be stress-tested with a parameter sweep instead of a single set of values.

| Gap | Why it matters | Mitigation in sim |
|---|---|---|
| Rope mechanics (soft-rope bending/twist, internal friction, plasticity) | Changes how loops open and whether a pull tightens the knot | Sweep stiffness, damping, and rope-rope friction; report success across the range |
| Contact and friction (rope-table, rope-rope) | Loose knots depend on friction | Sweep friction coefficients |
| Penetration and tunneling at high speed | A rope passing through itself would make the success check meaningless | Speed limits, timestep check, test that the knot invariant stays the same under aggressive drags |
| Idealized grasp (weld) | Real grippers slip, pinch two strands, or miss | Slip threshold, grasp position noise, random miss probability |
| Rendered images | No glare, shadows, texture, or arm occlusion | Add noise, blur and lighting jitter; occlude the image where the arm would be; also report results with the oracle perception |
| Force sensing | Current-based estimates are noisy, biased and slow | Noise, bias drift, lag and quantization model; sweep noise level |
| Arm kinematics and reach | Not modeled, since no robot model is assumed | Keep grasps inside a reachable box; report move distances |

### 4.5 Test plan

**Unit tests**
- Topology: a known unknot (circle) gives 0 crossings, a trefoil and a simulated open overhand give knotted, and a figure-8 gives knotted. Results are the same under rotation, translation and resampling. A twisted unknot (Reidemeister I loops) gives unknotted.
- Simulator: no self-pass-through. Drag one segment hard through another strand, then check that the minimum distance between non-adjacent segments stays at least 0.9 × diameter and that the knot type does not change. Also check that the rope settles stably and the length is preserved within 2%.
- Generator: 100 seeds each produce a rope that is knotted after settling, has no initial penetration, and stays inside the workspace.
- Sensors: under static hanging and known-mass loads, force readings agree with the analytic value within a tolerance. Camera pixels map to table coordinates within 1–2 px.
- Perception: on rendered images, the crossing count and over/under match ground truth on ≥ X% of frames. X will be measured, not assumed.
- Control: on a rope anchored to a fixed point, the pull stops within one step of crossing the force limit.
- Architecture: an import-graph test that keeps `mujoco` out of planner, control, perception and topology.

**Integration and evaluation**
- `eval/run_trials.py` runs N = 200 seeded knots (or more if runtime allows). It reports success rate with a 95% Wilson interval, moves per success (mean and median), and failures grouped by cause.
- **Paired comparison** of force feedback on vs off, using the same seeds.
- Perception ablation: oracle perception vs image-based perception.
- Robustness sweeps over friction, stiffness, and force and perception noise.
- **Statistical note:** 20 physical trials give a coarse estimate. Even 20/20 only bounds the true success rate above about 83% (95% confidence). So the simulation bar should be set high (for example, ≥ 95% across the sweep) before moving to hardware.

### 4.6 Work split for parallel subagents (after approval)

I will write `core/types.py` and the interfaces first. After that, these tasks touch separate files and can run in parallel:
1. `sim/` (rope model, simulator, sensors) and `hardware/sim_arms.py`
2. `topology/` (diagram, invariants, check)
3. `knots/generator.py` (uses `core` types; checked with `topology` during integration)
4. `perception/` (oracle and image-based)
5. `control/` and `planner/`

I then integrate the parts, write `eval/` and the visualization, run the experiments, and write `docs/results.md` using only measured numbers.

---

## 5. Questions for you

1. **Camera type:** RGB only, or **RGB-D** (depth)? Depth makes over/under detection at crossings much more reliable. If the real camera will be RGB-only, I will plan for that from the start.
2. **Force sensing:** Will force come from a wrist load cell or force/torque sensor, or from motor current on cheap servos? This sets the noise model and a realistic force limit. A ballpark tension limit in newtons would also help.
3. **Rope and motion:** Approximate rope **length, diameter and material**? Are both ends free? Are the arms allowed to **lift** the rope a few centimeters, or only slide it along the table?
4. **Perception scope for this stage:** Is it acceptable that the main baseline numbers use **oracle perception** (sim state with realistic noise), with the image-based pipeline reported as a separate, probably lower number? The alternative is that image-only perception is required for any number to count.
5. **Bar for "ready for hardware":** What simulated success rate, and over which parameter ranges, would you accept before the first 20 physical trials? My suggested default is ≥ 95% over 200 seeds across the friction and stiffness sweep.
