# Third-party components

Code written for this project is under MIT-0 (`LICENSE`). The files below are not.

## NVARC (Apache License 2.0)

`gpu/arc_loader.py` and `gpu/arc_decoder.py` are reproduced unchanged from the NVARC solution to
ARC Prize 2025 by Ivan Sorokin and Jean-Francois Puget. `gpu/arc_solver_traced.py` and
`gpu/starter_traced.py` are derived from the same source and were modified by Manu Nicholas Jacob
in 2026: per-task and per-batch telemetry, configurable budget knobs (training augmentations, decode
groups, per-task cap, proportional-share cap, staged screening, queue order, repeat passes) and
inline correctness logging. The module docstrings describe the changes.

They are used under the Apache License 2.0 (`LICENSES/Apache-2.0.txt`), the licence shown on the
original Kaggle notebook `sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue` (competition source
`arc-prize-2025`) and on its helper `sorokin/pip-install-unsloth-flash-patch`. The copy this
project worked from, `kaiserm/nvarc-winning-solution-2025-4xl4s`, shows no licence of its own and is
a near-verbatim fork of that notebook (99.76% of code characters match). The NVARC GitHub repository
(github.com/1ytic/NVARC) has no licence file; nothing here is taken from it.

`gpu/arc_paths.py` is this project's own code (MIT-0). The two notebooks in `kaggle/` and the
builders in `builders/` embed copies of the `gpu/` files and carry the same terms for those parts.
The earlier repository github.com/manunicholasjacob/arc-budget did not redistribute NVARC files;
this release does, under the Apache 2.0 terms above.

## Not redistributed

- Model checkpoint `sorokin/qwen3_4b_grids15_sft139` (Kaggle, Apache 2.0; base model Qwen3-4B,
  Apache 2.0). The notebooks mount it from Kaggle.
- ARC-AGI-2 tasks and solutions (Apache 2.0, ARC Prize Foundation). The data here follow the files of
  the Kaggle competition arc-prize-2026-arc-agi-2; github.com/arcprize/ARC-AGI-2 holds the same 120
  evaluation tasks with five fewer test outputs (see `README.md`). The traces, the symbolic profiles
  and `data/reference_submission.json` contain task ids, grid hashes and shapes, scores and
  correctness flags, not grids. `DATASHEET.md` says how the hashes are made and what they let a
  reader confirm.
