# Pre-registration 3: does the optimal-cap result transfer to the neural system?

Written 24 Dec 2026, before any of the analyses below has been run. The two earlier
pre-registrations (7 and 8 Aug 2026) live in the arc-budget repository (`paper/PREREGISTRATION.md`,
`paper/PREREGISTRATION_2.md`). This one adds four experiments for the journal version.

What has been looked at before writing this: the per-task summary of the 120-task reference trace
(mean 619 s per task, TTT 202 s, 9 tasks stopped by the 1200 s cap, 111 complete), the symbolic
deadline and theory results on the 1000-task training split, and the staged-versus-reference totals.
No deadline replay of the neural trace has been run. No GPU run of a capped configuration exists.

Data (sha256 in `data/SHA256SUMS`): `reference_full_trace.json` (NVARC reproduction, 120 public
evaluation tasks, L4x4, kgmon selection), `staged_full_trace.json`, `ttt_sweep.jsonl`,
`profile_training_cap60000_d3.json`.

## Background in one paragraph

On the symbolic solver (training split, 1000 tasks) the best constant per-task cap under a hard
deadline sits at r = cap / (B/N) of about 0.8, the derivation E[min(c, X)] = B/N places the cliff at
r of about 1, and the loss is asymmetric (halving the cap costs about 4%, doubling it about 23%).
The lab notebook left one question open: whether this holds for the LLM plus test-time-training
pipeline, where each task pays a fixed training stage before any decoding and most tasks finish
on their own below the cap. The neural trace is held out from the derivation: nothing in the
theory was fitted to it.

## E1. Deadline replay of the neural trace (offline)

**Replay model.** In the instrumented solver the per-task cap is checked before each decode batch
(`arc_solver_traced.py`, `decode_batches`), and test-time training always runs to completion. A
task under cap c therefore runs its TTT stage and then every decode batch whose start offset from
the task start is at most c. Batch offsets come from the logged TTT seconds plus the logged
seconds of earlier batches (per-task overhead outside TTT and decode is under 3 s and is placed
before TTT). Four workers take tasks from one FIFO queue in the logged order. A task that starts
after the deadline D scores zero. A batch counts only if it ends before D (pessimistic rule;
the optimistic rule, counting any batch that starts before D, is reported as a sensitivity check).
Credit uses the deployed kgmon vote over the candidates of the batches that ran, scored per test
output as the competition does. For caps above 1200 s the 9 tasks the reference run cut at
1200 s are held at their observed cost, because their longer behaviour is not in the trace.

**Budgets.** Per-task share s = B/N = 4D/120 in {250, 300, 350, 400, 450, 500, 550, 600} seconds,
all below the 619 s mean natural cost, so the deadline binds at every point.

**Policies.** Fixed caps on a grid r in geomspace(0.25, 4, 25) plus r = 1.67 (NVARC's nominal
ratio, 1200 s against 720 s per task on the hidden split). Proportional-share controller,
cap = alpha * time_left * 4 / tasks_left, clamped to [120, 1800] s, exactly as implemented.

**Prediction from the theory.** c* solves E_i[cost_i(c)] = s, where cost_i(c) is task i's cost
under cap c in the replay. r*_pred = c*/s. Where no c satisfies it (s below the mean cost floor),
the budget is reported as infeasible for any cap.

**Hypotheses, fixed now.**
- H1 (location). At every feasible budget, the replayed credit at r*_pred is at least 95% of the
  best fixed cap on the grid.
- H2 (asymmetry). With r* the measured argmax, the median over budgets of V(r*/2)/V(r*) exceeds the
  median of V(2r*)/V(r*).
- H3 (cost of the nominal ratio). V(r*_pred) minus V(1.67) is positive, with a paired bootstrap 95%
  CI that excludes zero, at every budget with s at most 450 s.
- H4 (no tuning). The controller with alpha = 0.8, a value fixed from the symbolic study's median
  r* and not tuned on this trace, scores at least 95% of the best fixed cap at every budget.

**Expectation, stated so a confirming result can be judged.** Because a large share of NVARC tasks
finish below any sensible cap and every task pays about 200 s of training first, I expect r*_pred
above 1 (unlike the symbolic solver), H1 and H4 to hold, and H3 to hold only at the tightest
budgets. If H1 fails at more than two of the eight budgets, the derivation does not transfer to
the neural system and the paper says so.

**Uncertainty.** 2000 bootstrap resamples of the 120 tasks with replacement; the queue order is
re-drawn at random in each resample because the logged order is arbitrary JSON key order. All
policies are scored on the same resamples (paired). Point estimates use the logged order.

## E2. Binding-deadline validation on the GPU (Kaggle)

Design fixed now; the deadline value and the numeric predictions go into an addendum committed
after E1 and before any push.

- Same 120 public evaluation tasks, logged order, same instrumented solver, kgmon selection,
  L4x4 if Kaggle still offers it (otherwise the shape used is recorded and the replay re-derived
  for it from the run's own trace).
- Deadline D chosen from the E1 grid as the share s where the replay predicts the largest
  controller-minus-nominal gap, subject to two arms costing at most 10 h of GPU quota in total.
- Arm A: fixed cap c = 1.67 * s. Arm B: proportional controller, alpha = 0.8.
- Primary outcome: credit(B) minus credit(A), with a paired task bootstrap 95% CI and an exact
  McNemar test on per-task any-credit.
- Secondary: each arm's observed credit and tasks served against the E1 replay prediction for the
  same deadline and policy. Agreement criterion fixed now: within 3.0 credit (2.5 percentage
  points) of the prediction.
- Private kernels only. No leaderboard submission.

## E3. The staged negative result on the subset the batch-index bug did not touch (offline)

The staged run of 8 Aug probed only the first test output of multi-output tasks (bug recorded in
the lab notebook, 8 Aug). On single-output tasks the probe was correct. Criterion carried over
unchanged from pre-registration 1: if screening loses more than 20% of the tasks the reference
solves, the policy is a negative result. Computed on single-output tasks only, with an exact
McNemar test and a Wilson 95% CI on the lost fraction. Expectation: the negative result holds on
the clean subset, because every task lost in the full comparison produced zero probe candidates.
If it does not hold, the full-split negative result is reported as confounded by the bug.

## E4. Confidence intervals on every headline number of the Kaggle writeup (offline)

Task-level bootstrap (2000 resamples) or Wilson intervals, as appropriate, for: share of wall
clock on tasks with no correct candidate; the three cost AUCs; cost-quartile solve counts;
selection headroom (oracle minus deployed); probmul replay gain; the never-solved likelihood
change across the training ladder (paired bootstrap over the 12 tasks); the L4 and A100 fits
and their length-sensitivity ratio. No new claim is made from E4; it sizes the old ones.

## What will not be reported as a headline

Anything not listed above. Exploratory results are labelled exploratory.
