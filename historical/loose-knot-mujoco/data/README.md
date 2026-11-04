# HISTORICAL ONLY — earlier MuJoCo experiments

These records belong to the earlier loose-knot approach, including experiments
with tighter initial geometry (`dev_tight`) and rejected/mixed runs. They are
preserved for reproducibility, not active tight-knot development or physical
hardware qualification. Do not pool them into current scores.

Every trial archive and metadata file was relocated without changing its Git blob.
Commands and original run paths inside records intentionally remain unchanged.
`historical/manifest.json` maps original repository paths to archive paths and
records the exact original blob IDs. Counts below are historical inventory values.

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
| `dev_stress_mu15` | Rope-on-rope friction 1.5, oracle | 10db0fa | 32 | FF 5 N: 16/16; no FF: 16/16 |
| `dev_tight` | Tighter generated knots (6 cm loop), MuJoCo rope, oracle | 4d403cb | 24 | FF 5 N: 9/12; no FF: 9/12 |
| `discarded_test_clump_main_a72ea61` | DISCARDED: stopped to fix second-review findings; not reported | a72ea61 | 16 | FF 5 N: 8/8; no FF: 8/8 |
| `discarded_test_clump_main_mixed_versions` | DISCARDED: code changed while running (mixed versions); not reported | 4d8cc68 | 8 | FF 5 N: 4/4; no FF: 4/4 |
| `test_camera_limits` | HELD-OUT (stopped early): trace-based planner, camera, limits 2/10/20 N | 8d2ac93 | 107 | FF 10 N: 23/36; FF 2 N: 23/36; FF 20 N: 23/35 |
| `test_camera_main` | HELD-OUT: trace-based planner, camera, 5 N vs no FF, loose knots (MuJoCo rope) | a25c6d0 | 400 | FF 5 N: 149/200; no FF: 149/200 |
| `test_clump_limits` | HELD-OUT: clump method, camera, limits 2/10/20 N, loose knots (MuJoCo rope) | 2f9e44b | 120 | FF 10 N: 39/40; FF 2 N: 39/40; FF 20 N: 39/40 |
| `test_clump_main` | HELD-OUT: clump method, camera, 5 N vs no FF, loose knots (MuJoCo rope) - in results.md section 1 | 2f9e44b | 200 | FF 5 N: 98/100; no FF: 98/100 |
| `test_oracle_anchored` | HELD-OUT (stopped early): anchored trace-based variant, limits 2/5/10/20 N and no FF | 8d2ac93 | 185 | FF 10 N: 35/37; FF 2 N: 34/37; FF 20 N: 35/37; FF 5 N: 35/37; no FF: 35/37 |
| `test_oracle_main` | HELD-OUT: trace-based planner, oracle, 5 N vs no FF, loose knots (MuJoCo rope) | f072dd4 | 400 | FF 5 N: 190/200; no FF: 190/200 |
