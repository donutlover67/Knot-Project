# Integrating the real tight-knot machine

Target: a compact tightened overhand knot in one cord. Begin with the
[two-tweezer demonstration](filming-checklist.md). This guide describes future
hardware integration, not an already validated physical rig. All example force
settings below are uncalibrated configuration examples, not approved values for
the actual cord or equipment.

This guide takes you from parts on a table to the 20-trial test. The untying
method, safety layer, calibration math and logging are already written and
tested against mock hardware. What you add is one small Python module that
talks to your specific arms, grippers, load cells and camera.

## 1. What the software expects

| Device | Requirement |
|---|---|
| 2 arms | Position control of the gripper tool point. The arm accepts a new target every 20 ms (`control.control_period`). The wrist can rotate the jaws about the vertical axis. Reach about 0.6 m from the base. |
| 2 grippers | Parallel jaws that open and close on a 10 mm rope. They report whether they are holding something, for example from the jaw gap. |
| 2 load cells | Between each wrist and gripper, 3-axis. 1-axis also works if you return it as `[0, 0, f]` with matching calibration. |
| 1 camera | Overhead RGB-D, about 0.9 m above the table, looking straight down. Depth registered to color, images rectified (no lens distortion). |
| Table and rope | Plain light table, rope in a contrasting color (default: blue rope, beige table; the thresholds are in `CameraPerceptionParams`). |

Default layout (`knotbot/config.py`, all values overridable):
- Arm bases at x = ±0.45 m from the table center.
- Rope area ±0.40 × ±0.30 m.
- Rope 0.8 m long.

## 2. Write the drivers

Implement the four classes in `knotbot/hardware/drivers.py` (`ArmDriver`,
`GripperDriver`, `LoadCellDriver`, `RGBDCameraDriver`) for your devices, in a
module of your own. Then add a factory function:

```python
# mydrivers.py
def make_drivers():
    return {"arms": [MyArm("/dev/ttyUSB0"), MyArm("/dev/ttyUSB1")],
            "grippers": [MyGripper(0), MyGripper(1)],
            "load_cells": [MyLoadCell(0), MyLoadCell(1)],
            "camera": MyRGBDCamera()}
```

Rules:
- Each driver works in its own native frame (arm base frame, sensor frame) and
  in SI units. The calibration file maps everything into the table frame.
- `command_position` must not block. It receives a target at most one control
  period's worth of motion away.
- Raise an exception on any device error. The safety layer turns it into an
  emergency stop.

`knotbot/hardware/mock.py` is a complete working example on fake devices.

## 3. Calibrate

All procedures are in `knotbot/hardware/calibration.py`, and their math is
tested. Save the result with `RigCalibration.save("calibration.json")`.

1. **Camera intrinsics.** Use the camera vendor's values for the rectified
   color stream (fx, fy, cx, cy, width, height).
2. **Camera pose.** Put at least 4 markers (better 6) at known table positions,
   spread over the whole area. Read each marker's pixel and depth, then call
   `calibrate_camera_pose(...)`. It rejects nearly collinear markers. Check that
   the returned RMS is a few millimeters.
3. **Arm base poses.** For each arm, jog the tool point onto at least 4 table
   markers and record the arm's own coordinates. Then call
   `calibrate_arm_base(...)`. The arm bases used for reach checks come from this
   step, not from the config.
4. **Load cells.**
   - Zero and scale: `fit_load_cell(unloaded, loaded, mass_kg, axis)`, with a
     known hanging mass on each axis.
   - Mounting rotation: `fit_rotation(sensor_dirs, table_dirs)`, from forces
     applied along known table directions.
5. Write `rig.json`:

```json
{"calibration": "calibration.json",
 "config": {"rope": {"length": 0.8}, "control": {"force_limit": 5.0}},
 "safety": {"hard_force_limit": 25.0, "min_arm_separation": 0.06},
 "grasp":  {"approach_height": 0.06, "position_tolerance": 0.002}}
```

Set `grasp.position_tolerance` to your arms' repeatability, and
`safety.min_arm_separation` to the real size of your grippers.

## 4. Safety layer (always on)

`knotbot/hardware/real.py`:

- **Position limits.** Every commanded point is clipped to a safe box above the
  table and to each arm's reach.
- **Speed limit.** Speed is capped at `safety.max_speed`.
- **Emergency stop.** Any of the following stops both arms, opens both grippers,
  and latches the rig until an operator calls `reset_safety()`:
  - a load cell reads above `hard_force_limit`;
  - a driver reports a fault or raises an exception;
  - an arm falls more than `max_tracking_error` behind its setpoint (it is
    blocked);
  - a point-to-point move times out;
  - the arms would come within `min_arm_separation` of each other.
- **Latched means frozen.** While latched, nothing moves. A pending
  `SafetyStop` always reaches the operator: no layer above swallows it.
- **Ctrl-C** during a run also stops the arms and opens the grippers.
- **Force limits.** The untying method's soft force limit
  (`control.force_limit`, default 5 N) must be below the hard limit. Running
  without force feedback needs the explicit `--allow-no-force-feedback` flag.

## 5. First power-on

1. **Plan-only mode.** Nothing moves. The robot captures, perceives and plans,
   then writes `robot_logs/plan.png`:

   ```bash
   python -m knotbot.run_robot --rig rig.json --drivers mydrivers:make_drivers --plan-only
   ```

   The picture marks:
   - crossing spots (x),
   - rope ends (o),
   - the next pull (arrow).

   Check these against the real rope before moving anything.
2. **One episode.** Hold the e-stop:

   ```bash
   python -m knotbot.run_robot --rig rig.json --drivers mydrivers:make_drivers --trials 1
   ```

## 6. The 20-trial test

```bash
python -m knotbot.run_robot --rig rig.json --drivers mydrivers:make_drivers --trials 20 --log-dir trials_5N
```

Before each trial the operator prepares the same compact tightened overhand knot
and records the cord dimensions, preparation method, and initial image, then presses
Enter. The knot must remain compact after release; do not substitute a loose loop. After each trial the operator pulls the ends apart by hand and types
y or n. Output:
- `trials_5N/trials.csv`: one row per trial, with the robot's verdict and the
  operator's verdict.
- One folder per episode with every camera frame and `episode.json`. That file
  holds every pull, its force trace and its outcome.

Only after physical characterization and an approved rig-specific operating range,
comparison runs can use different configured limits. The historical CLI examples use `--force-limit 2`, `10` and `20`. To run
without force feedback, add
`--no-force-feedback --allow-no-force-feedback`.

## 7. What the robot does (the clump method)

See [current design](design.md). The anchored clump method:
1. One gripper anchors the knot while the other pulls a selected strand outward.
2. If the strand doesn't budge before the force limit, it switches to a
   different strand.
3. When the camera sees at most two simple crossings, it grabs both ends and
   pulls them apart under a low force limit (3 N).
4. If the ends come apart to 93% of the rope length and the camera then sees no
   crossing, the rope is untied.

## 8. Known limits before the first trials

Simulation numbers are in `docs/results.md`.
- The thresholds were tuned in simulation, and every physical number is
  uncalibrated. Measure these on the real rig first:
  - the tension at which the target real tight knot "doesn't budge";
  - the real gripper's capture radius;
  - the size of a crossing spot as the real camera sees it
    (`ClumpParams.single_crossing_max_area`).
- The earlier MuJoCo rope could pass through itself when cinched; that evidence
  is archived under `historical/`. The default PBD model addresses selected contact
  failures, but its force response and material parameters still need calibration
  against the real cord. Neither simulator establishes hardware performance.
- If a rope end lies against another strand, the camera does not see it as an
  end. The robot then cannot run the end-pull confirmation and keeps pulling
  until it runs out of moves, even when the rope is already untied. The
  operator's verdict in `trials.csv` is the ground truth.

