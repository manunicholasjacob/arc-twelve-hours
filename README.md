# Where the Twelve Hours Go: trace, replay and analysis

Data and code for "Where the Twelve Hours Go: A Pre-registered Trace Study of Test-Time Compute
Under a Hard Deadline on ARC-AGI-2" (Manu Nicholas Jacob, 2026). Code under MIT-0 except the NVARC
files listed in `THIRD_PARTY_NOTICES.md` (Apache 2.0). Data description: `DATASHEET.md`.

Scores on the public evaluation split are the author's own, computed from the published solutions,
and are not verified by the ARC Prize Foundation.

## Layout

    data/        traces, ladder, symbolic profiles and outputs (see DATASHEET.md)
    src/         replay, analyses, figures, number generator, E2 notebook builder
    gpu/         instrumented solver run on Kaggle (NVARC-derived, Apache 2.0)
    symbolic/    61-primitive search instrument and its deadline/theory/robustness scripts (MIT-0)
    prereg/      pre-registrations, the E2 addendum and the E2 outcome
    kaggle/      the two E2 notebooks as pushed (private on Kaggle; they failed at model load)
    runs/        E2 traces (error records only)
    results/     outputs of every analysis script
    SHA256SUMS   checksums of every file

## Reproduce

Python 3.11 or later with numpy, scipy, scikit-learn and matplotlib. Install with `pip install -r requirements.txt`
(tested versions). The evaluation solutions file is needed only for `grid_hash.py` and for one check
in `r1_analyses.py` (scoring the saved submission file); without it `r1_analyses.py` prints a warning
and skips that check. To run them, place `arc-agi_evaluation_solutions.json` from the Kaggle competition data
(arc-prize-2026-arc-agi-2) in `data/`. That file has 172 test outputs for the 120 evaluation tasks, 49
of them with more than one, and all evaluation-split data and scores here use it. The ARC Prize Foundation
also publishes the tasks at github.com/arcprize/ARC-AGI-2 under Apache 2.0 in a per-task layout, but
that copy has 167 test outputs and 45 such tasks: the first test output of 4a21e3da, abc82100,
b6f77b65, f560132c and faa9f03d is not there, and the other 167 outputs are identical. Against the
Kaggle file the saved submission scores 31.33 of 120. Against the GitHub files it scores 30.67 if
attempts are matched to outputs by position, and 31.67 if they are matched to the right outputs.

    python src/nvarc_deadline.py            # E1 replay and bootstrap (about 15 min)
    python src/verify_e1.py                 # independent re-implementation of E1
    python src/e1_fluid_exploratory.py      # exploratory fluid model
    python src/e3_e4_intervals.py           # E3 and E4
    python src/r1_analyses.py               # robustness, policies, run-to-run, ladder checks
    python src/r2_analyses.py ladder        # ladder tests
    python src/r2_analyses.py misc          #   per-budget rates, cross-run caps, staged GPU-hours
    python src/r2_analyses.py groups        #   decode-group rule and policies over 200 orders (several minutes)
    python src/r2_analyses.py floor         #   training-floor ablation
    python src/r2_analyses.py boot          #   paired bootstraps against the 1.67 cap (2000 resamples)
    python src/r2_analyses.py grid          #   H1 on coarser and finer ratio grids
    python src/verify_r2.py                 # independent re-implementation of the r2 logged-order numbers
    python src/deadline_run_check.py        # replay against the four-hour run that hit its deadline
    python src/grid_hash.py                 # check the stored hashes against the published solutions
    python src/make_numbers.py --out OUT    # every number and table in the paper
    python src/figures_llm.py --sweep data/ttt_sweep.jsonl --trace data/reference_full_trace.json --outdir OUT
    python src/fig_cap_curves.py --out OUT
    cd symbolic && python -m experiments.theory ../data/profile_training_cap60000_d3.json
    cd symbolic && python -m experiments.e1_shares ../data/profile_training_cap60000_d3.json --trace ../data/reference_full_trace.json --out ../results/symbolic_e1_shares.json
                                            # the symbolic cap sweep at the budget shares of E1

The symbolic profiles themselves are produced by `symbolic/experiments/run_profile.py` from the
ARC-AGI-2 training and evaluation challenges (about 25 minutes on 16 cores).

## Pre-registration and deviations

`prereg/august/` holds the two August 2026 pre-registrations unchanged. The first (7 Aug) was
written while the reference and staged runs were executing, after 87 reference tasks had been
scored; the second (8 Aug) describes a follow-up that was never run. Both were first posted
publicly in October 2026 in github.com/manunicholasjacob/arc-budget (those copies differ only in dash
and symbol characters), which also holds the four
neural-system data files used here. `prereg/PREREGISTRATION_3.md` and `prereg/E2_ADDENDUM.md`
(24 Dec 2026) specify E1 to E4; E1, E3 and E4 use data recorded in August. This repository was made
public after all of them and starts from a single commit. `prereg/COMMIT_RECORD.md` lists the dates
from the private repository where the work was done; they are author-set and not independently
timestamped.

Deviations, also listed in the paper's appendix:
- H1 was registered as holding at every feasible budget. It failed on both runs and in every random
  queue order. The "at least six of eight" figures refer to a separate registered line for calling
  the derivation non-transferable; the reference run's logged order crosses that line.
- The E2 addendum, written after E1, removed the pre-registration's fallback to another machine;
  E2 was not run (`prereg/E2_OUTCOME.md`).
- E3's criterion was applied as a gross count; net of gained tasks the loss is below the threshold.
- Everything in `r1_analyses.py`, `r2_analyses.py` and the policy tables is exploratory.

## Hosting and maintenance

Hosted at github.com/manunicholasjacob/arc-twelve-hours, with an archival copy on Zenodo
(all versions: doi.org/10.5281/zenodo.25664151). Questions and corrections: open an issue on the
repository. The author maintains it.

## Changes in 1.0.2

- `data/deadline_run_trace.json` and `data/deadline_run_queue_order.json` added: an August 2026 run of the same
  configuration with a four-hour limit. It reached its deadline after 87 of 120 tasks.
- `src/deadline_run_check.py` and `results/deadline_run_check.json` added: that run compared with replays of the two full
  traces, with and without a deadline. The comparison was made after E1 and is exploratory.
- No other data file changed.

## Changes in 1.0.1

- README and `THIRD_PARTY_NOTICES.md`: which copy of the evaluation solutions the data use.
- `symbolic/experiments/e1_shares.py` and `results/symbolic_e1_shares.json` added: the symbolic cap
  sweep at the budget shares of E1.
- `src/make_numbers.py`: H1 shares over random orders printed to one decimal; three macros added.
- `src/figures_llm.py`: the bars in the right panel of Figure 1 no longer use the colour that marks
  solved tasks in the left panel.
- No data file changed.
