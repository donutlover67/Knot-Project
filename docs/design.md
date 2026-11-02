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
- Solver: CG with an elliptic friction cone at a 2 ms timestep. In the prototype, CG was
  about 4× faster than Newton with many table contacts.
- Grasping: each gripper is a mocap body. A weld constraint to the nearest rope body is
  switched on at grasp time. The load cell reads the weld constraint force, filtered through
  the sensor model.
- Headless rendering uses OSMesa (EGL is not available in the container).

## 4. Sim-to-real gaps (tracked)

| Gap | Effect | How it is handled here |
|---|---|---|
| Cable model vs braided cotton (internal friction, plasticity, flattening) | Loop opening and cinching behaviour | Stiffness and friction sweeps; parameters marked uncalibrated |
| Friction (rope–table, rope–rope) | Decides whether a pull slides or tightens the knot | Sweep in results |
| Ideal weld grasp | Real grippers slip, pinch two strands, or miss | Slip force threshold, placement noise, miss probability |
| Rendered images | No glare, shadows, arm occlusion; depth sensor noise structure differs | Noise, quantization, lighting jitter; grippers parked out of view while capturing |
| Load cell | Bias drift, gripper/arm dynamics, cable drag | Bias, lag, noise, quantization model |
| Arm kinematics | No arm model; only a reach circle per arm | Reach check before every move |
