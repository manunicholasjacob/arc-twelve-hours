# E2 addendum: deadline, arms and numeric predictions

Written 24 Dec 2026 after E1, E3 and E4 were run (results in `results/`) and before either E2
notebook was pushed. PREREGISTRATION_3.md fixed the design; this fixes the numbers.

## Choice of deadline

The pre-registration said: pick the share s from the E1 grid where the replay predicts the largest
controller-minus-nominal gap, subject to two arms costing at most 10 h of GPU quota. That wording
did not say signed or absolute. Point estimates of controller minus nominal (credit, logged order):
250 s: -5.17; 300 s: +2.67; 350 s: +1.67; 400 s: +0.33; 450 s: -1.00; 500 s: -1.00; 550 s: -3.00;
600 s: -3.00. At 120 tasks, s = 300 s needs a 2.5 h solver deadline per arm, about 2.8 h of session
time and about 11 h of quota for two arms at the L4x4 rate (2x), which breaks the 10 h limit. The
largest absolute gap that fits is s = 250 s (7,500 s of solver time per worker, about 9.6 h of quota
for both arms). I take s = 250 s and read "largest gap" as absolute. This is a choice made after
seeing E1, which the pre-registration allowed; it is recorded here so it cannot be presented as
anything else.

## Arms (identical except for the cap policy)

- 120 public evaluation tasks, logged order (`data/reference_queue_order.json`), 4 workers, L4x4,
  16 TTT augmentations, 4 decode groups, kgmon selection, cosine schedule, no staging, one pass.
- Solver files in `gpu/`: the August compete-run solver plus the 8 Aug batch-index fix, which only
  touches telemetry (`g` field, screen features) and the staged path. On the unstaged path the
  code that trains, decodes and selects is unchanged from the reference run.
- Deadline: set immediately before the solver starts, 7,500 s plus a 240 s allowance for the
  staggered model load. The effective budget of each worker is recovered from its first
  `time_left` record and the replay is re-run with those per-worker deadlines
  (`simulate(..., Dw=...)`) for the agreement check.
- Arm A (`arc-ttc-e2-nominal`): fixed cap 417.5 s (1.67 x 250).
- Arm B (`arc-ttc-e2-controller`): cap = 0.8 x time_left x 4 / tasks_left, clamped to [120, 1800] s.

## Numeric predictions (replay of the reference trace, logged order)

| arm | credit (pessimistic) | credit (optimistic) | tasks served |
|---|---|---|---|
| A nominal | 17.83 | 17.83 | 76 |
| B controller | 12.67 | 12.67 | 117 |
| B minus A | -5.17 (bootstrap median -3.00, 95% CI -8.83 to +3.33) | | |

So the replay predicts the label-free controller LOSES at this budget: it serves almost every task
but leaves most of them too little decode time after the ~203 s training stage, while the fixed cap
serves 76 tasks properly. That is the inverted asymmetry E1 found (H2 failed), and E2 is now a
direct test of it on hardware.

- Primary outcome (unchanged): credit(B) minus credit(A), paired bootstrap 95% CI, exact McNemar on
  per-task any-credit. Prediction: negative.
- Secondary (unchanged criterion): each arm within 3.0 credit of its replay prediction recomputed
  with the run's per-worker deadlines.
- If Kaggle no longer offers L4x4 to this competition's notebooks, E2 is not run on other hardware
  in this round; the paper reports E2 as not run, and why.
