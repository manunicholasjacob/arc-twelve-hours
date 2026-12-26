# Pre-registration 2: staged screening plus repeat passes

Written **2026-08-08, before the run is pushed**, after the first staged configuration was scored
and recorded as a negative result. This is a different claim from the one just refuted, so it gets
its own predictions rather than a reinterpretation of the old ones.

## What was refuted, and what is being claimed instead

Pre-registration 1 predicted staged would land at or slightly below the reference. It did:
−7 solves, −47% wall clock, 26% of solvable tasks lost to a probe whose recall turned out to be
**74%**, not the 100% a 21-task sample had suggested. By the criterion fixed in advance (>20% lost
means the signal is too weak to act on) that is a negative result and the notebook records it as
one.

The new claim is narrower and follows from why it failed:

> Screening does not beat the reference by spending less. It beats it by making a **second full
> pass affordable inside the same deadline**, which the reference cannot afford at all.

Two mechanisms, both measured rather than assumed:

1. **Budget.** On the private split's 240 tasks the reference needs about 10.5 h of 12 (630 s per
   task, 4 GPUs). Staged needs about 5.7 h (341 s per task, measured over all 120 evaluation
   tasks). One fits a second pass; the other does not.
2. **Recall compounding.** A task screened out in pass 1 is re-probed in pass 2 under a different
   augmentation seed. Per-pass recall of 74% gives 1 − 0.26² ≈ **93%** over two passes, which
   attacks the exact failure that sank configuration 1.

## Predictions

| quantity | prediction | basis |
|---|---|---|
| passes completed on the private 240-task split | **2**, with pass 3 truncated by the deadline | 5.68 h per pass measured; 11.83 h usable |
| solvable tasks lost to screening after 2 passes | **5–12%** (was 26% at one pass) | 74% per-pass recall compounding, minus correlation between passes |
| staged-multi solves vs reference, per 87 comparable tasks | **+0 to +6** | recovers most of the 9 lost, plus pooled candidates from two adapters |
| staged-multi leaderboard vs reference | **equal to +4 points** | above; the reference is the same code with one pass |
| wall clock, staged-multi vs reference | **−5% to +10%** | two staged passes ≈ one reference pass by construction |

## What would refute it

- **Recall after two passes is not better than after one.** Then the passes are correlated — the
  same tasks fail the probe every time regardless of seed — and the screening signal is measuring
  a fixed property of the task rather than a noisy sample. That would be a *more* interesting
  finding than the policy working, and it is the outcome I would bet on second.
- **Staged-multi does not beat single-pass staged.** Then pooling candidates across passes is not
  helping, which would contradict the decode-batch novelty measurements.
- **It beats the reference by more than 5 points.** Suspicious; check whether the gain is
  concentrated in tasks where the reference's later decode batches outvoted a correct answer.

## Honest prior

I expect this to come out **roughly level with the reference, not clearly above it**. The
compounding argument assumes pass-to-pass independence that probably does not hold: the 9 tasks
lost in pass 1 produced *zero* candidates in the probe, and a task that produces nothing at 16
training samples under one augmentation seed will likely produce nothing under another. If that is
right, the honest headline stays "screening buys efficiency, not accuracy" and the paper's
contribution remains the measurements rather than the policy.

That is a perfectly good paper. It is worth being clear about this now, before the number arrives,
so that a level result does not get written up as a win.

## Analysis plan

`experiments/paired.py`, unchanged, plus one addition specified here in advance: recall measured
separately after pass 1 and after pass 2, on the same tasks, to test the compounding claim
directly rather than inferring it from the totals.

## Quota note

30 h weekly, 14:17 consumed and the reference run still going. This configuration costs about 11 h
of quota for the commit run alone, so it waits for the reset rather than competing with a run
already in flight. `ARCB_LIMIT=60` shortens the commit run only — the scored rerun is never
limited, which is enforced in `starter_traced.py` and worth re-checking before pushing, because
getting it wrong would truncate the submission itself.
