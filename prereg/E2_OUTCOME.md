# E2 outcome (24 Dec 2026)

Both arms pushed 21:30 UTC (private kernels arc-ttc-e2-nominal, arc-ttc-e2-controller, version 1).
Kaggle no longer gives this competition's notebooks the L4x4 machine: both ran on a two-GPU machine
(traces show ranks 0 and 1 only) and every task failed at model load with
"ValueError: Your setup doesn't support bf16/gpu. You need Ampere+ GPU with cuda>=11.0".
Each worker stopped after its consecutive-failure limit, so quota use was minutes.
Per E2_ADDENDUM.md, E2 is not moved to other hardware in this round; the paper reports it as not run.
Outputs kept in runs/e2_nominal and runs/e2_controller (traces only).
