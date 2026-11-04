# Active evidence: tight-knot development simulations

The goal is physical untying of a compact tightened overhand knot. **No physical
robot success rate is established by the committed evidence reviewed here.**
Historical loose-knot MuJoCo results, including the 98/100 headline, are separately
preserved in [historical results](../historical/loose-knot-mujoco/docs/results.md).

## PBD development observations

These are records from earlier commits, not new benchmarks of the current HEAD.
The same development seeds 600–611 were used for tuning. Counts below were checked
directly from the committed compressed JSONL archives during reconciliation.

- `dev_tight_clump_v3`, commit `e4e52b3`, 20 moves: strict untying was 3/12 at 5 N,
  2/12 at 10 N, 5/12 at 15 N, 5/12 at 20 N, and 7/12 without force feedback.
  Robot-confirmed completion was respectively 3, 1, 4, 4, and 3 of 12.
- `dev_strat_nofeed40`, commit `05b1335`, 15 N and 40 moves: strict untying was
  11/12, but robot-confirmed completion was only 5/12. Feed moves were disabled.

See [active run inventory](../data/README.md) for the other development variants,
their recorded commits, and their archived counts. Other inventory rows are copied
from the original data index, not independently recounted here.

These differences combine strategy and budget changes; they are not a controlled
estimate of any one change. No force value here should be transferred directly to
real hardware. Higher development scores do not establish held-out generalization.

## What must be measured next

1. A real two-tweezer sequence that opens the target knot, including failures.
2. Real gripping, strand visibility, material response, and required motions.
3. Hardware execution and reliable recognition of completion, scored separately.
4. Logged physical trials with the knot preparation and cord measurements recorded.

Keep simulation untying, robot-confirmed completion, human demonstration success,
and autonomous physical success as separate quantities. Historical files must never
be silently pooled with active development runs or physical outcomes.
