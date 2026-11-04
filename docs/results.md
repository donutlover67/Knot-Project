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

## Completion recognition correction (November 4, 2026)

Archived `dev_strat_nofeed40` records show that five of six untied-but-unconfirmed
cases had already spent three ordinary confirmation attempts while still knotted.
The controller then prohibited all later tests. A grasp miss also consumed that
budget even though it never tested knot resistance.

The correction reserves one additional physical confirmation attempt after the
ordinary failure cap, only when the camera sees zero crossing spots and both ends.
Missed grasps no longer consume ordinary or reserved confirmation budgets. They
still consume episode moves and retry spacing. Force limits, physical pull-apart
requirements, post-test camera confirmation, error handling, and the overall move
budget are unchanged. Camera appearance alone cannot declare success.

A paired development comparison on seeds 600–611 used current base
`519d599cc8845a5864bd4536c011005e98b7052b`, PBD tight knots, camera perception,
15 N strand pulls, 40 moves, and no feed moves, on Windows/Python 3.12 with GLFW:
- Prior gating control: 10/12 strictly untied, 8/12 robot-confirmed, 0 false-done.
- Corrected gating: 10/12 strictly untied, 9/12 robot-confirmed, 0 false-done.
- Seed 611 now retries after a missed grasp and passes confirmation.
- Seed 607 remains untied but unconfirmed at the move limit; seeds 602 and 605
  remain knotted. Completion recognition is not fully solved.

These results are not directly comparable with the older 11/12 and 5/12 totals:
code revision/environment differ. Both conditions in this comparison used the
same local environment. The control used the initial reserved-recheck implementation
with its reserve disabled and original grasp-failure accounting, reproducing the
prior gating. An exploratory reserve-only run also gave 10/12 untied and 8/12
confirmed; the measured improvement here comes from allowing another grasp attempt.
The reserved-clear-view case is exercised by regression tests, not demonstrated
as a benchmark improvement in these 12 cases.

Raw records and code-hash/configuration metadata are in
`data/trials/dev_completion_recheck_off/` and
`data/trials/dev_completion_recheck_on/`.
This is a small reused development set, not held-out validation or hardware evidence.
The simulator's strict knot check supplies the evaluation labels; controller
decisions use only camera observations and hardware feedback.

Validation: 57 targeted tests passed, including new budget-exhaustion, missed-grasp,
physical rejection, camera disagreement, bounded-retry, and SafetyStop regressions.
The interrupted-run/checkpointing issue was not changed.
