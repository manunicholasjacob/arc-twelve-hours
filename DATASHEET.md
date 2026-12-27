# Datasheet

## What the data are

Instrumented runs of the NVARC solution to ARC Prize 2025 (Qwen3-4B grid model, per-task LoRA
test-time training, augmented depth-first decoding, augmentation re-scoring, vote) on the 120 public
ARC-AGI-2 evaluation tasks (the Kaggle competition files, 172 test outputs; see `README.md`), plus a training-budget ladder and a symbolic-solver profile.

| file | what | records |
|---|---|---|
| `reference_full_trace.json` | reference run, Kaggle L4x4, Aug 2026, deployed vote (kgmon) | 120 tasks |
| `compete_trace.json` | second run, same configuration; probmul vote applied after decoding | 120 tasks |
| `deadline_run_trace.json` | earlier run, same configuration, four-hour limit, stopped at its deadline | 87 tasks |
| `staged_full_trace.json` | staged screening run (probe bug on multi-output tasks, see paper) | 120 tasks |
| `*_queue_order.json` | queue order used by each run (task-file key order) | 120 ids |
| `ttt_sweep.jsonl` | training ladder, Colab A100, 16 to 256 samples, one decode group | 21 tasks x 5 |
| `profile_training_cap60000_d3.json` | symbolic per-task cost ladders, training split | 1000 tasks |
| `profile_evaluation_*.json` | symbolic profiles, evaluation split (depth 3 and 4) | 120 tasks |
| `theory_training.json`, `robustness_training.json`, `deadline_training.json` | symbolic analysis outputs | |
| `reference_submission.json` | the reference run's two attempts per test output, as hashes | 120 tasks |

## Fields (neural traces)

Per task (`records[]`): `key` task id; `rank` worker; `order` position taken; `t_get` seconds since
the worker started; `time_left` seconds to the deadline at task start; `task_seconds` cap in force;
`n_train_aug`, `n_batch_groups`, `lora_r` configuration; `ttt` {`seconds`, `n_samples`,
`train_loss`, `loss_history`, `peak_mem_mb`, `prompt_tokens`}; `decode_seconds`; `total_seconds`;
`stopped` (`complete`, `task_timeout`, `global_deadline`); `n_test`; `any_correct`; `screen_after_1`,
`screen_final`, `screen_decision` (staged run). Per decode batch (`batches[]`): `i` flat index
(one record per decode group and test output; use the per-output group index, see paper), `g`
group index where present, `seconds`, `cands[]`. Per candidate: `sub` augmented view id,
`test_idx`, `beam` beam negative log-likelihood, `aug` eight augmentation negative
log-likelihoods, `hash` 64-bit grid hash, `shape`, `correct`. Workers (`workers[]`): served tasks,
queue left at exit, worker seconds. Units are seconds and nats.

## Fields (symbolic profiles)

One record per task: `task_id`; `n_demo`, `n_test`; `ladder[]`, one entry per program that fits the
demonstrations (`cost` in node expansions when it was found, `program`, `tail`, `preds` one grid hash
per test output, `correct`); `truth` one hash of the published solution per test output; `used`,
`seconds`, `states_seen`, `stopped`; `feat` label-free task features; `progress`, `best_partial`,
`best_shape_match`; `loo_score`, `loo_cost`, `loo_seconds` leave-one-out check. The evaluation
profiles have empty ladders: no program fitted the demonstrations.

## Grid hashes

No grid is stored as cells, neither the published solutions nor the systems' answers. Every hash is
the first 16 hexadecimal digits (64 bits) of a digest, without salt. `src/grid_hash.py` holds both
rules.

- Symbolic profiles (`truth`, `preds`): SHA-256 over one byte for the height, one byte for the width
  and one byte per cell (0 to 9), row by row.
- Traces, `ttt_sweep.jsonl` (`hash`) and `reference_submission.json` (`attempt_1`, `attempt_2`):
  SHA-1 over the text `(height, width)` followed by one byte per cell, row by row. A submitted attempt
  can therefore be matched to the candidate it came from. An attempt slot the system left empty was
  submitted as a single 0 cell and has the hash `6ef3df5f19620e58` (33 of 344).

The scripts only test hashes for equality, so replays and scores are the same as with the grids. A
reader who has a grid can confirm whether it is the recorded answer. The `correct` flags allow the
same for the published solution. A hash of a very small grid can also be reversed by trying every
grid of that size: 103 of the 1,076 training outputs have at most nine cells. The smallest evaluation
output has 16.

## Known issues

- The staged run's probe decoded only the first test output of multi-output tasks.
- Nine reference tasks were cut at the 1200 s cap; their longer behaviour is not observed.
- The ladder ran on a different platform (Colab A100) from the traces (Kaggle L4x4).
- The Kaggle description of submission 55343440 says "25.4% credit"; that figure predates a
  batch-index correction. The trace and the submission file give 26.11% (31.33 of 120).
- Two runs of the same configuration differ: training is seeded but its final loss differs on all
  120 tasks, and the re-scoring augmentations are seeded with Python's string hash, which changes
  between processes unless PYTHONHASHSEED is fixed.
- `robustness_training.json` and `deadline_training.json` were written before `fixed_cap` in
  `symbolic/experiments/deadline.py` credited the task running at the deadline. With the released code
  the median penalty stays at 38.1% and its interval becomes 26.4 to 52.5% instead of 26.7 to 52.5%.
  `theory_training.json` matches the released code.
- Decode groups: one batch record is written per (decode group, test output), group-major. For
  replay, the first k groups are the first k x n_test records of a task.

## Licence, hosting, maintenance

Data and code written for the project: MIT-0. NVARC-derived files: Apache 2.0. Hosted on GitHub
(manunicholasjacob/arc-twelve-hours) with an archival copy on Zenodo (10.5281/zenodo.25664151);
maintained by the author.
Contact: repository issues.

## Author responsibility

The author bears responsibility for any violation of rights arising from this release and confirms
that the data are released under the licences stated here. No personal data are included. ARC-AGI-2
tasks and solutions are not redistributed; the files carry task ids, grid hashes, shapes, scores and
correctness flags, as described under "Grid hashes".
