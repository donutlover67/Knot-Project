# Saved trial data

Raw records of every simulation run in this project, one JSON object per trial,
compressed with gzip. They are the data behind `docs/results.md` and `docs/design.md`.

* Dev runs (`dev_*`) use seeds below 100000 and were used for tuning.
* Held-out runs (`test_*`) use seeds 100000 and up; they were never used for tuning.
* `discarded_*` runs were stopped and are not reported anywhere (reason in the table).
* Runs before the switch to the PBD rope (everything except `dev_tight_clump_*` and
  `dev_strat_*`) used the MuJoCo rope and loose knots.

Each record has the trial `spec` (seed, perception, planner, knot format, force feedback and
limit, overrides), the ground-truth start and final knot state, every move with its
force trace summary and its effect on the knot, end-pull tests, and wall time.

Read a run:

```python
import gzip, json
recs = [json.loads(l) for l in gzip.open("data/trials/dev_strat_nofeed40/trials.jsonl.gz", "rt")]
```

Summarize a run (same tables as `docs/results.md`):

```bash
python -m knotbot.eval.summarize <(zcat data/trials/test_clump_main/trials.jsonl.gz)
```

"Untied" below is the strict ground-truth check (no knot under either way of closing the
open rope). The commit is the code version the run started at.

| Run | What it tested | Commit | Trials | Untied per condition |
|---|---|---|---|---|
| `dev_anchored` | Anchored-pull variant of the trace-based planner, oracle | ceecd5f | 24 | FF 5 N: 12/12; no FF: 12/12 |
| `dev_camera_perc2` | Camera perception after mid-episode tuning (dev seeds 300-339) | f072dd4 | 40 | FF 5 N: 18/40 |
| `dev_camera_perc_base300` | Camera perception before mid-episode tuning (dev seeds 300-339) |  | 40 | FF 5 N: 19/40 |
| `dev_camera_recover` | Camera + lift-the-top-strand recovery (dev seeds 400-439) | a25c6d0 | 40 | FF 5 N: 31/40 |
| `dev_camera_v1` | Trace-based planner with camera perception | 10db0fa | 40 | FF 5 N: 23/40 |
| `dev_cc_v0` | Trace-based planner tuning step 0 (penetration fault relaxed), oracle | 8767ffa | 40 | FF 5 N: 28/40 |
| `dev_cc_v1` | Trace-based planner tuning step 1 (anchor redesign, never give up), oracle | 43550a3 | 40 | FF 5 N: 36/40 |
| `dev_cc_v2` | Trace-based planner tuning step 2 (pull the 'under' end), oracle | 3a60b78 | 40 | FF 5 N: 38/40 |
| `dev_cc_v3` | Trace-based planner tuning step 3 (recenter, table-edge penalty), oracle | 3a60b78 | 40 | FF 5 N: 40/40 |
| `dev_cc_v3b` | Same code as v3 on unseen dev seeds 40-99, oracle | 3a60b78 | 120 | FF 5 N: 60/60; no FF: 60/60 |
| `dev_cc_v4` | Trace-based planner final, limits 2/5/20 N and no FF, oracle | 3a60b78 | 160 | FF 2 N: 40/40; FF 20 N: 40/40; FF 5 N: 40/40; no FF: 40/40 |
| `dev_oracle_v1` | Trace-based planner, first version, oracle perception (dev seeds 0-39) | fc5359d | 80 | FF 5 N: 24/40; no FF: 23/40 |
| `dev_strat_anchorclose` | Tight knots, 15 N: anchor close to the knot | 05b1335 | 12 | FF 15 N: 7/12 |
| `dev_strat_feed` | Tight knots, 15 N: with loosening (push-in) moves, 20-move budget | 05b1335 | 12 | FF 15 N: 7/12 |
| `dev_strat_feed40` | Tight knots, 15 N: with loosening moves, 40-move budget | 05b1335 | 12 | FF 15 N: 10/12 |
| `dev_strat_liftshort` | Tight knots, 15 N: lift 5 cm, short 4 cm pulls | 05b1335 | 12 | FF 15 N: 2/12 |
| `dev_strat_nofeed40` | Tight knots, 15 N: without loosening moves, 40-move budget | 05b1335 | 12 | FF 15 N: 11/12 |
| `dev_strat_perp` | Tight knots, 15 N: pull across the rope first | 90bdf29 | 12 | FF 15 N: 6/12 |
| `dev_strat_perp_close` | Tight knots, 15 N: across + close anchor | 05b1335 | 12 | FF 15 N: 4/12 |
| `dev_stress_mu15` | Rope-on-rope friction 1.5, oracle | 10db0fa | 32 | FF 5 N: 16/16; no FF: 16/16 |
| `dev_tight` | Tighter generated knots (6 cm loop), MuJoCo rope, oracle | 4d403cb | 24 | FF 5 N: 9/12; no FF: 9/12 |
| `dev_tight_clump_v1` | Tight knots (PBD rope), clump method without anchor, 5 N vs no FF | cb17402 | 24 | FF 5 N: 4/12; no FF: 10/12 |
| `dev_tight_clump_v2` | Tight knots, anchored clump pulls, rigid rope/grip (slips at 25 N) | 6b75ab5 | 24 | FF 5 N: 5/12; no FF: 7/12 |
| `dev_tight_clump_v3` | Tight knots, anchored pulls, rope stretch + grip give; limits 5/10/15/20 N and no FF | e4e52b3 | 60 | FF 10 N: 2/12; FF 15 N: 5/12; FF 20 N: 5/12; FF 5 N: 3/12; no FF: 7/12 |
| `discarded_test_clump_main_a72ea61` | DISCARDED: stopped to fix second-review findings; not reported | a72ea61 | 16 | FF 5 N: 8/8; no FF: 8/8 |
| `discarded_test_clump_main_mixed_versions` | DISCARDED: code changed while running (mixed versions); not reported | 4d8cc68 | 8 | FF 5 N: 4/4; no FF: 4/4 |
| `test_camera_limits` | HELD-OUT (stopped early): trace-based planner, camera, limits 2/10/20 N | 8d2ac93 | 107 | FF 10 N: 23/36; FF 2 N: 23/36; FF 20 N: 23/35 |
| `test_camera_main` | HELD-OUT: trace-based planner, camera, 5 N vs no FF, loose knots (MuJoCo rope) | a25c6d0 | 400 | FF 5 N: 149/200; no FF: 149/200 |
| `test_clump_limits` | HELD-OUT: clump method, camera, limits 2/10/20 N, loose knots (MuJoCo rope) | 2f9e44b | 120 | FF 10 N: 39/40; FF 2 N: 39/40; FF 20 N: 39/40 |
| `test_clump_main` | HELD-OUT: clump method, camera, 5 N vs no FF, loose knots (MuJoCo rope) - in results.md section 1 | 2f9e44b | 200 | FF 5 N: 98/100; no FF: 98/100 |
| `test_oracle_anchored` | HELD-OUT (stopped early): anchored trace-based variant, limits 2/5/10/20 N and no FF | 8d2ac93 | 185 | FF 10 N: 35/37; FF 2 N: 34/37; FF 20 N: 35/37; FF 5 N: 35/37; no FF: 35/37 |
| `test_oracle_main` | HELD-OUT: trace-based planner, oracle, 5 N vs no FF, loose knots (MuJoCo rope) | f072dd4 | 400 | FF 5 N: 190/200; no FF: 190/200 |
