# Active trial data: PBD tight-knot development

`data/trials/` contains `dev_tight_clump_*`, `dev_strat_*`, and
`dev_completion_recheck_*` tight-knot development archives.
These use tight knots in the PBD simulator. They are development/tuning runs,
not held-out validation, training data for a deployed model, or physical trials.
Each `meta.json` retains its original commit and command; JSONL records retain
their original parameters and outcomes. No recorded result has been rewritten.

Older MuJoCo experiments moved to
[the historical data archive](../historical/loose-knot-mujoco/data/README.md).
The old `dev_tight` name meant a tighter generated MuJoCo shape, not the current
PBD tightened-knot format; that run is historical too.

Active workflows should enumerate `data/trials/`, not recursively aggregate the
whole repository. Historical comparisons require an explicit historical path and
must report their simulator, knot format, and code revision separately.

```python
import gzip, json
with gzip.open("data/trials/dev_strat_nofeed40/trials.jsonl.gz", "rt") as f:
    records = [json.loads(line) for line in f]
```

## Inventory

The counts below are retained from the original index. The v3 and nofeed40 counts
were independently checked; see [results](../docs/results.md). “Untied” is the
strict simulator check, not necessarily robot-confirmed completion.

| Run | What it tested | Commit | Trials | Untied per condition |
|---|---|---|---|---|
| `dev_strat_anchorclose` | Tight knots, 15 N: anchor close to the knot | 05b1335 | 12 | FF 15 N: 7/12 |
| `dev_strat_feed` | Tight knots, 15 N: with loosening (push-in) moves, 20-move budget | 05b1335 | 12 | FF 15 N: 7/12 |
| `dev_strat_feed40` | Tight knots, 15 N: with loosening moves, 40-move budget | 05b1335 | 12 | FF 15 N: 10/12 |
| `dev_strat_liftshort` | Tight knots, 15 N: lift 5 cm, short 4 cm pulls | 05b1335 | 12 | FF 15 N: 2/12 |
| `dev_strat_nofeed40` | Tight knots, 15 N: without loosening moves, 40-move budget | 05b1335 | 12 | FF 15 N: 11/12 |
| `dev_strat_perp` | Tight knots, 15 N: pull across the rope first | 90bdf29 | 12 | FF 15 N: 6/12 |
| `dev_strat_perp_close` | Tight knots, 15 N: across + close anchor | 05b1335 | 12 | FF 15 N: 4/12 |
| `dev_tight_clump_v1` | Tight knots (PBD rope), clump method without anchor, 5 N vs no FF | cb17402 | 24 | FF 5 N: 4/12; no FF: 10/12 |
| `dev_tight_clump_v2` | Tight knots, anchored clump pulls, rigid rope/grip (slips at 25 N) | 6b75ab5 | 24 | FF 5 N: 5/12; no FF: 7/12 |
| `dev_tight_clump_v3` | Tight knots, anchored pulls, rope stretch + grip give; limits 5/10/15/20 N and no FF | e4e52b3 | 60 | FF 10 N: 2/12; FF 15 N: 5/12; FF 20 N: 5/12; FF 5 N: 3/12; no FF: 7/12 |

## Completion-gating comparison

- `dev_completion_recheck_off`: prior-gating control, seeds 600–611, 10/12 strictly untied, 8/12 robot-confirmed, zero false-done.
- `dev_completion_recheck_on`: corrected gating, same seeds/settings, 10/12 strictly untied, 9/12 robot-confirmed, zero false-done.

Both use PBD tight knots, 15 N, and 40 moves. Metadata record the tested planner
file hash, base revision, and control/treatment distinction. These are new development
records, not extensions of the historical run or held-out evidence. See
[results](../docs/results.md) for limitations.
