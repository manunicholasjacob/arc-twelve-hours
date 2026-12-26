# Pre-registration: what the paired runs should show

Written **2026-08-07, while both runs are still executing**, before seeing any result. Committed
so that the comparison below is a prediction rather than a story told afterwards. Timestamped by
its position in the lab notebook and by the runs' own start times.

The two runs differ in exactly one thing: **when** the training budget is committed. Same model,
same code, same total training samples in the same order, same decode schedule, same hardware,
same 12 h deadline, same 120-task evaluation split.

- `arc-budget-reference-configuration` — single-shot, as published.
- `arc-budget-staged-allocation` — 1/8 of the training budget, one decode batch, then finish only
  if that probe produced at least one candidate grid.

---

## The headline prediction, and it is not the flattering one

> **The staged configuration will score at or slightly below the reference on the leaderboard,
> while consuming substantially less compute.**

The reasoning is in the measurements already taken, and it is worth stating plainly because it
runs against what I would like to be true. Freed compute is only worth something if it has
somewhere to go. Both configurations serve all 120 evaluation tasks well inside 12 hours; the
reference needs about 10.5 h for the private split's 240 tasks. **Neither queue is
oversubscribed.** So the staged run banks time it cannot spend, and pays for it with whatever
solves the probe screens out incorrectly.

If staged *beats* reference on accuracy, I should be suspicious rather than pleased, and go
looking for the reason — most likely that screening removed tasks whose late decode batches were
producing wrong candidates that outvoted correct ones.

## Specific, falsifiable numbers

| quantity | prediction | basis |
|---|---|---|
| tasks screened out | **35–55%** | 38% on the sweep (13/21 kept), 60% on the smoke (n=10), 18% on the trace at *full* training |
| mean per-task wall clock, staged vs reference | **−30% to −50%** | smoke showed −56% but on an unrepresentative first-10 subset |
| solvable tasks lost to screening | **0–15%** of those the reference solves | sweep says 0/9, smoke says 1/4; both samples tiny |
| reference leaderboard score | **28–34%** | 30.3% credit measured on 87 eval tasks; the 32.6–33.9 public cluster |
| staged leaderboard score | **24–33%**, most likely 1–4 points below reference | above, minus screening losses, with no way to spend the saving |
| solves per hour, staged vs reference | **+10% to +60%** | +14% on the smoke; the trace says screened-out tasks are the expensive ones |

## What would make me change the paper's claims

- **Screening loses more than 20% of solvable tasks.** Then the AUC-0.70 signal is too weak to
  act on, the staged policy is a negative result, and the paper says so. The measurement findings
  stand regardless; only the policy section changes.
- **Screened-out fraction below 20%.** Then the probe at 1/8 training is far less discriminating
  on a full split than on either small sample, and the "cheap probe is the better screen" result
  needs restating as sample-specific.
- **Staged wall clock is not meaningfully lower.** Then something is wrong with the
  implementation, not the idea — most likely that screened-out tasks were not the expensive ones.
- **Staged beats reference by more than 3 points.** Treat as suspicious. Check whether late decode
  batches are actively harmful under the voting rule, which the trace hints at (credit per hour
  falls monotonically across batches: 2.72, 2.69, 2.20, 2.08).

## What this run cannot settle

- Whether staging plus a second pass beats the reference. That is the configuration that would
  actually *use* the freed time, and it is deliberately not being tested here, because mixing two
  changes would make neither attributable. It is next week's run.
- Whether the effect holds on the private split. The commit run measures the public evaluation
  split; the leaderboard score comes from a hidden 240-task set with a different composition.
- Recall of the probe as a general number. Two small samples disagree (0/9 vs 1/4). 120 tasks will
  narrow it but not settle it.

## Analysis plan, fixed in advance

1. Per-task join of the two traces on task id; report solves and wall clock for each.
2. Screening confusion matrix: of the tasks the reference solved, how many did staged screen out.
3. Wall-clock decomposition, screened versus promoted.
4. Leaderboard scores side by side.

No other comparisons will be reported as headline results. Anything else found is exploratory and
will be labelled as such.
