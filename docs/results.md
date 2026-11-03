# Measured Results (simulation)

Every number here was produced by a run in this repository. Each row gives the run directory
under `runs/` (not committed: large and regenerable) and the commit it ran at.

**These are simulation results.** The simulator is a development tool and every physical
parameter is uncalibrated (`docs/design.md` §4). The only result that counts for the project is
the 20-trial physical test (`docs/hardware.md` §6).

## How to read the numbers

- **Held-out knots.** Test seeds 100000+ were never used for tuning. Development ("dev") seeds
  below 100000 were used to build and tune.
- **Untied (strict).** At the end of the episode the simulator's true rope centerline is
  unknotted under **both** ways of closing the open rope: over the top and under the table.
- **Physical pull-apart check (sim only).** The simulator grabs both ends and pulls them apart. An
  untied rope comes out straight with 0 crossings; a knotted rope keeps its knot.
- **Robot-confirmed.** The robot's own judgement, from its sensors only, matched the ground truth.
- **95% CI.** Wilson interval. With 100 trials, even 100/100 only shows a true rate above about 96%.

## 1. Main result: the clump-pulling method with the camera

The project owner's method (`docs/design.md` §9) on 100 held-out knots, camera only.
Commit `2f9e44b`, run `runs/test_clump_main`, max 20 moves.

| Condition | Trials | Untied (strict) | Rate (95% CI) | Moves per success (mean / median / max) | Robot confirmed untied | Robot said untied while still knotted |
|---|---|---|---|---|---|---|
| Force limit 5 N | 100 | 98 | **98.0%** (93.0–99.4) | 11.7 / 11 / 20 | 95 | **0** |
| No force feedback | 100 | 98 | **98.0%** (93.0–99.4) | 11.7 / 11 / 20 | 95 | **0** |

**Against the owner's sim target for camera perception (≥ 85%):** met on held-out knots.

**The 2 failures** (seeds 100007 and 100071, the same in both conditions):
- Both ran out of the 20-move budget.
- The physical pull-apart check, re-run on both, pulled each rope straight with 0 crossings.
- They are knotted only under the under-the-table closure. They are open ropes lying in a
  configuration that this one closure counts as knotted.
- **Physically, all 100 of 100 ropes ended untied.**

**How episodes ended (force limit 5 N):**
- 95 ended with the robot confirming "untied" (end-pull test passed and the camera saw no
  crossing); 5 ran out of moves.
- The robot never claimed a knotted rope was untied.
- **Camera cross-check.** 5 end-pull tests got the ends apart, but the camera still saw a crossing,
  so the robot did not stop. This is the slip-through check working.
- **End-pull tests:**

  | Outcome | Count |
  |---|---|
  | passed | 95 |
  | unreachable (followed by a recenter move) | 14 |
  | grasp failed | 8 |
  | camera disagreed | 5 |
  | unsafe (followed by a separate-ends move) | 3 |
  | stopped at the 3 N force limit | 2 |
  | error | 1 |
- **Moves:**

  | Move | Count |
  |---|---|
  | strand pulls | 998 |
  | expose-end | 62 |
  | recenter | 14 |
  | separate-ends | 3 |

  29 of these moves were grasps that missed (the simulator's 3% miss chance).

**What each strand pull did to the knot** (ground-truth knot core length before and after):

| Pulls | Untied it | Loosened | Unchanged | Tightened | Rope already untied |
|---|---|---|---|---|---|
| 1077 | 81 | 445 | 115 | 326 | 108 |

- About 30% of pulls tightened the knot, but the episode recovers with later pulls.
- "Rope already untied" counts pulls made after the knot was gone but before the robot could
  confirm it, usually because a rope end was hidden against the rope.

**Peak tension during strand pulls:** median 0.7 N, 90th percentile 0.8 N, maximum 2.1 N.
- No strand pull reached the 5 N limit.
- With and without force feedback, the episodes were move-for-move the same, except in the
  end-pull tests: 2 tests stopped at the 3 N limit with force feedback, and without it 2 tests
  ended with the rope slipping out of a gripper.

## 2. Force feedback and the force limit

### 2a. Clump method, limits 2 / 10 / 20 N

The first 40 held-out knots (seeds 100000–100039), camera, commit `2f9e44b`, run
`runs/test_clump_limits`. The 5 N row is the same 40 seeds taken from §1.

| Strand-pull force limit | Untied (strict) | Robot confirmed | Robot said untied while knotted | Strand pulls stopped at limit | Max strand-pull tension | Pulls that tightened the knot |
|---|---|---|---|---|---|---|
| 2 N | 39/40 (97.5%) | 38 | 0 | 0 / 417 | 2.1 N | 113 / 417 |
| 5 N | 39/40 | 38 | 0 | 0 | 2.1 N | 113 |
| 10 N | 39/40 (97.5%) | 38 | 0 | 0 / 417 | 2.1 N | 113 / 417 |
| 20 N | 39/40 (97.5%) | 38 | 0 | 0 / 417 | 2.1 N | 113 / 417 |

- **All four limits produced identical episodes.** No strand pull ever reached even 2 N, so the
  limit never acted.
- **The end-pull confirmation test** has its own fixed limit (`ClumpParams.end_test_force_limit`,
  3 N), which this sweep did not change. One end-pull test per condition stopped there, at a peak
  of 3.7 N.
- **The failure** (seed 100007) is the same as in §1. It is physically untied by the pull-apart
  check.
- **Conclusion for the simulator:** in the clump method, a strand pull on a loose knot moves rope
  at well under 2 N. Whether a given limit improves untying or tightens the knot cannot be
  answered here. In this simulator the knot never builds the tension that a limit acts on (§2b).
  It has to be measured on the real rope.

### 2b. What the simulator can and cannot say about force feedback

- **In the default methods, pulls never load the rope above a few newtons.** With one arm pulling
  and nothing holding the knot, the rope slides on the table instead of going taut.
  - Clump method: maximum 2.1 N.
  - Trace-based baseline: maximum 6.4 N, and 1 of 747 pulls stopped at 5 N.

  So force feedback changed nothing there (§1 and §3).
- **A knot pulled tight crushes instead of building tension.** In the simulator, soft contacts let
  the knot crush through itself before the load cell reads more than about 1 N. This was seen in
  end-pull tests on knotted ropes on dev seeds.

  **The simulator therefore understates how much tension a real knot builds.** On the real rope,
  the force limit is expected to stop pulls and end-pull tests much more often than here.
- **The one simulated setting where tension builds:** a variant of the trace-based planner that
  holds the knot with the second arm while pulling. Held-out knots, oracle perception, commit
  `8d2ac93`, run `runs/test_oracle_anchored`. The run was stopped early by decision, at 37 knots
  per condition.

| Limit | Untied | Pulls stopped at limit | Gripper slips (rope pulled out at 25 N) | Peak tension p90 / max (N) | Pulls that tightened the knot |
|---|---|---|---|---|---|
| 2 N | 34/37 (91.9%) | 26 / 171 | 0 | 2.7 / 5.6 | 30 |
| 5 N | 35/37 (94.6%) | 19 / 169 | 0 | 5.2 / 12.6 | 31 |
| 10 N | 35/37 (94.6%) | 20 / 177 | 0 | 12.0 / 18.7 | 34 |
| 20 N | 35/37 (94.6%) | 0 / 173 | 20 | 15.3 / 21.4 | 35 |
| No force feedback | 35/37 (94.6%) | 0 / 173 | 20 | 15.3 / 21.4 | 35 |

**Reading this:**
- **Untying.** No limit changed how many knots got untied by a measurable amount. The 2 N limit
  untied one fewer knot, which is within noise (McNemar p = 1).
- **Peak load.** The limit did control the load on the rope and grippers. At 2 N and 5 N there
  were no slips and peak tension stayed far lower.
- **20 N vs. no limit.** 20 N behaved exactly like no force feedback. The rope slipped out of the
  gripper (25 N) before the 20 N limit could act.
- **Tightening.** Lower limits tightened the knot slightly less often (30 vs 35 pulls), which is
  also within noise.

**Recommendation for hardware:** start at 5 N as planned, and log every stop (the trial protocol
does this). Measure on the real rope the tension at which a loose knot "doesn't budge" before
changing the limit.

## 3. The earlier trace-based method (for comparison)

The first planner (`docs/design.md` §8) traces the whole rope and pulls the end whose tail passes
under its last crossing. Held-out knots, max 12 moves.

| Perception | Condition | Trials | Untied | Rate (95% CI) | Moves per success | Robot stopped while still knotted | Run / commit |
|---|---|---|---|---|---|---|---|
| Oracle (upper bound) | 5 N | 200 | 190 | 95.0% (91.0–97.3) | 3.43 | 3 | `test_oracle_main` / `f072dd4` |
| Oracle (upper bound) | none | 200 | 190 | 95.0% (91.0–97.3) | 3.43 | 3 | same |
| Camera | 5 N | 200 | 149 | 74.5% (68.0–80.0) | 3.17 | 34 | `test_camera_main` / `a25c6d0` |
| Camera | none | 200 | 149 | 74.5% (68.0–80.0) | 3.17 | 34 | same |

**Notes:**
- **Oracle "false done".** The 3 oracle cases where the robot stopped while the strict check said
  knotted (seeds 100069, 100074, 100181) all pulled straight with 0 crossings in the physical
  pull-apart check. They are physically untied.
- **Camera limit sweep.** This was stopped early when the method changed (`test_camera_limits`,
  commit `8d2ac93`, about 36 knots per limit):

  | Limit | Untied |
  |---|---|
  | 2 N | 23/36 |
  | 10 N | 23/36 |
  | 20 N | 23/35 |

  No pull reached any limit.
- **Why the method was replaced.** The trace-based method is efficient: about 3 moves against
  about 12 for the clump method. But it depends on the camera tracing the whole rope correctly.
  It lost about 20 points going from oracle to camera, mainly because the camera could not trace
  ropes whose strands end up stacked mid-episode. The clump method needs much less from the camera
  and reached 98% with it.

## 4. Development history (dev seeds only)

These runs were used for tuning, so they are not unbiased estimates.

| Run | What changed | Result |
|---|---|---|
| `dev_oracle_v1` | First trace-based planner, oracle | 24/40 (FF 5 N), 23/40 (no FF) |
| `dev_cc_v0` … `dev_cc_v4` | Planner tuning: pull the "under" end, unanchored pulls, recenter, never give up | 28/40 → 36/40 → 38/40 → 40/40. The final version untied 40/40 at 2 N, 5 N, 20 N and with no FF |
| `dev_camera_v1` | Trace-based planner with camera | 23/40 |
| `dev_camera_recover` | + lift-the-top-strand recovery when the camera cannot trace | 31/40 |
| `dev_tight` | Tighter knots (loop 6 cm), oracle | 9/12 with and without FF; peak 4.8 N, no force stops |
| `dev_stress_mu15` | Rope–rope friction 1.5 (vs 0.6), oracle | 16/16 with and without FF; peak 5.5 N |
| `dev_anchored` | Anchored-pull variant, oracle | 12/12 both. FF 5 N: 6 force stops; no FF: 5 slips at up to 18.8 N |
| (single trials, seeds 800–812) | Clump method during development and after each review fix | 8/8 untied, 6/8 confirmed by the robot |

## 5. Gaps between these results and the real machine

Details are in `docs/design.md` §4.
- **Rope and contact model.** Nothing is calibrated: stiffness, friction, contact softness and the
  fact that the simulated rope cannot stretch.
- **Knots don't build tension in the sim** (§2b), so force-limit effects are understated.
- **Ideal grasp.** The simulated grasp is a weld to the top strand. It ignores the jaw angle and
  grasp height, which the real hardware layer does use.
- **Clean rendered camera.** No glare, texture, depth holes or arm occlusion. The crossing-spot
  size threshold (6 cm²) was measured on rendered ropes and must be re-measured with the real
  camera and rope.
- **No arm model.** Only reach disks, plus a check on the distance between the two tool points.
- **Robot speed.** About 12 moves per knot. Each move includes a grasp, lift, pull, lowering,
  release and parking, so expect several minutes per knot on inexpensive arms. This is an
  estimate, not a measurement. Reducing moves is the next step once the method works on
  hardware.
