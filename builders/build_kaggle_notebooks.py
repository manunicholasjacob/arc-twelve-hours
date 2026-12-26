"""Assemble the instrumented GPU notebook (trace mode or submission mode).

  python kaggle/build_gpu_notebook.py trace       # short labelled run, gathers telemetry
  python kaggle/build_gpu_notebook.py submission  # full 12 h run, writes submission.json

Both modes share one solver file; only the environment differs. Keeping them the
same code is deliberate — a measurement taken in trace mode has to describe the
thing that actually gets submitted.
"""
from __future__ import annotations

import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = os.path.join(ROOT, "gpu")

ATTRIB = '''\
# ARC-AGI-2 — instrumented test-time compute
#
# Solver core: NVARC, the ARC Prize 2025 winning solution (grid-SFT'd Qwen3 +
# per-task LoRA test-time training + augmented DFS decoding + augmentation
# re-scoring). That logic is reproduced faithfully and is NOT this project's
# contribution; it is the measurement subject.
#   base model:  sorokin/qwen3_4b_grids15_sft139
#   env patch:   sorokin/pip-install-unsloth-flash-patch
#
# Added here: per-task, per-stage telemetry; per-decode-batch candidate logs so
# that smaller decode budgets can be replayed offline rather than re-run; a
# label-free screening block built from quantities the pipeline already computes;
# and configurable budget knobs on the two compute axes.
'''

MODES = {
    # Validate the whole path on a handful of tasks before committing quota.
    # L4x4 burns GPU quota at 2x, so a failed 3 h run costs 6 h of a 30 h week.
    "smoke": dict(
        id="manunicholasjacob/arc-budget-gpu-smoke-test",
        title="ARC Budget: GPU smoke test",
        hours=0.6,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_TASK_SECONDS": "420", "ARCB_ORDER": "given", "ARCB_LIMIT": "8"},
        submission=False,
    ),
    # The reference configuration, run verbatim. TASK_SECONDS stays at NVARC's
    # 1200 s and CAP_ALPHA at 0 (fixed cap) so this measures the deployed system
    # rather than a variant of it. Three hours on 4 GPUs is a quarter of a real
    # run, so how many tasks get served here extrapolates directly to whether the
    # 12 h queue is oversubscribed — which is the decisive question, and it does
    # not need a full 12 h of quota to answer.
    "trace": dict(
        id="manunicholasjacob/arc-budget-instrumented-test-time-compute-trace",
        title="ARC Budget: instrumented test-time compute (trace)",
        # 8 smoke tasks averaged 420 s, so 120 eval tasks on 4 GPUs is ~3.5 h.
        # Budget 4 h for full coverage: this trace is the paper's main measurement
        # and a censored one would be much less useful.
        hours=4.0,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_TASK_SECONDS": "1200", "ARCB_CAP_ALPHA": "0",
             "ARCB_ORDER": "given", "ARCB_LIMIT": "0"},
        submission=False,
    ),
    # The reference configuration, for a like-for-like leaderboard comparison.
    "submission_ref": dict(
        id="manunicholasjacob/arc-budget-reference-configuration",
        title="ARC Budget: reference configuration",
        hours=12.0,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_TASK_SECONDS": "1200", "ARCB_CAP_ALPHA": "0",
             "ARCB_PASSES": "1", "ARCB_ORDER": "given", "ARCB_LIMIT": "0"},
        submission=True,
    ),
    # Staged allocation, short run, to prove the code path before a 12 h commit.
    "staged_smoke": dict(
        id="manunicholasjacob/arc-budget-staged-smoke",
        title="ARC Budget staged smoke",
        hours=0.7,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_TASK_SECONDS": "900", "ARCB_CAP_ALPHA": "0", "ARCB_PASSES": "1",
             "ARCB_STAGE1_AUG": "2", "ARCB_SCREEN_MIN_CAND": "1",
             "ARCB_ORDER": "given", "ARCB_LIMIT": "10"},
        submission=False,
    ),
    # Staged allocation, full run. Identical model, code and total budget to the
    # reference; the only difference is *when* the budget is committed. Every
    # task gets 1/8 of the training budget and one decode batch; a task only
    # finishes if that cheap evidence produced at least one candidate grid.
    #
    # Grounded in three measurements rather than intuition:
    #   - training measurably degrades tasks it cannot solve (dNLL +5.37, p=0.012)
    #   - 57% of tasks are never solved at any training budget, and 58.8% of
    #     wall-clock goes to tasks that never produce a correct candidate
    #   - candidate count after one cheap decode predicts solvability at AUC 0.70
    #     out of sample (n=85), and the permissive threshold was lossless on the
    #     15 tasks measured at both budgets while freeing 20% of the wall clock
    #
    # The threshold is the permissive one on purpose: the loss from screening out
    # a solvable task is a whole solve, while the gain from screening out a
    # hopeless one is only time.
    "submission_staged": dict(
        id="manunicholasjacob/arc-budget-staged-allocation",
        title="ARC Budget staged allocation",
        hours=12.0,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_TASK_SECONDS": "1200", "ARCB_CAP_ALPHA": "0", "ARCB_PASSES": "1",
             "ARCB_STAGE1_AUG": "2", "ARCB_SCREEN_MIN_CAND": "1",
             "ARCB_ORDER": "given", "ARCB_LIMIT": "0"},
        submission=True,
    ),
    # Staged screening + repeat passes. The head-to-head staged-vs-reference test
    # showed screening is a large efficiency win and a net accuracy LOSS on a
    # queue with slack (-7 solves, -47% wall clock, 26% of solvable tasks lost to
    # a probe with 74% recall). Freed time with nowhere to go is worth nothing.
    #
    # This is the configuration where it has somewhere to go. On the private
    # split's 240 tasks the reference needs ~10.5 h of 12 and cannot afford a
    # second pass; staged needs ~5.7 h and can. A second pass also attacks the
    # recall failure head on: a task screened out in pass 1 is re-probed in pass 2
    # under a different augmentation seed, so 74% per-pass recall compounds.
    #
    # Passes are enqueued pass-major, so running out of time drops bonus passes
    # rather than starving tasks. ARCB_LIMIT shortens the commit run only.
    "submission_staged_multi": dict(
        id="manunicholasjacob/arc-budget-staged-multipass",
        title="ARC Budget staged multipass",
        hours=12.0,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_TASK_SECONDS": "1200", "ARCB_CAP_ALPHA": "0", "ARCB_PASSES": "3",
             "ARCB_STAGE1_AUG": "2", "ARCB_SCREEN_MIN_CAND": "1",
             "ARCB_ORDER": "given", "ARCB_LIMIT": "60"},
        submission=True,
    ),
    # --- the clean paired pair -------------------------------------------
    # Identical to submission_ref / submission_staged except that BOTH use a
    # constant learning rate. Staging restarts the cosine schedule at the stage
    # boundary, which confounds "when the budget is committed" with "how the
    # optimiser decays". A constant rate removes that, so the pair differs in
    # exactly one thing. Both deviate from the published cosine schedule in the
    # same way, which is fine: they are compared to each other, not to it.
    "clean_ref": dict(
        id="manunicholasjacob/arc-budget-clean-reference",
        title="ARC Budget clean reference",
        hours=12.0,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_TASK_SECONDS": "1200", "ARCB_CAP_ALPHA": "0", "ARCB_PASSES": "1",
             "ARCB_LR_SCHED": "constant", "ARCB_WARMUP_RATIO": "0",
             "ARCB_ORDER": "given", "ARCB_LIMIT": "0"},
        submission=True,
    ),
    "clean_staged": dict(
        id="manunicholasjacob/arc-budget-clean-staged",
        title="ARC Budget clean staged",
        hours=12.0,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_TASK_SECONDS": "1200", "ARCB_CAP_ALPHA": "0", "ARCB_PASSES": "1",
             "ARCB_STAGE1_AUG": "2", "ARCB_SCREEN_MIN_CAND": "1",
             "ARCB_LR_SCHED": "constant", "ARCB_WARMUP_RATIO": "0",
             "ARCB_ORDER": "given", "ARCB_LIMIT": "0"},
        submission=True,
    ),
    # --- maximum-score attempt -------------------------------------------
    # Compute-identical to submission_ref in every respect; the ONLY difference
    # is the selection rule. That makes it both the best-scoring configuration
    # available and a controlled leaderboard test of the paper's largest claim —
    # that the selection stage discards accuracy the system already paid for.
    "compete": dict(
        id="manunicholasjacob/arc-budget-compete",
        title="ARC Budget compete",
        hours=12.0,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_DECODE_AUG_N": "2", "ARCB_TASK_SECONDS": "1200",
             "ARCB_CAP_ALPHA": "0", "ARCB_PASSES": "1",
             "ARCB_SELECT": "probmul",
             "ARCB_ORDER": "given", "ARCB_LIMIT": "0"},
        submission=True,
    ),
    # --- maximum-score attempt, v2 ---------------------------------------
    # compete, plus the one piece of free headroom the trace shows:
    #   * 7.5% of tasks hit the 1200 s cap and complete only 2.89 of 4 decode
    #     groups against 4.05 for the rest -- they are being truncated mid-decode
    #   * letting them finish costs 0.25 h of the 1.48 h the run leaves unused,
    #     so total demand stays at ~10.6 h of 11.8 and the queue tail is never
    #     at risk
    # Everything else is identical to compete. Deliberately NOT raising decode
    # groups: a fifth group costs ~85 s/task = 1.4 h, which exceeds the slack,
    # and overrunning the deadline starves the tail of the queue, where an
    # unserved task scores zero rather than merely less.
    "compete_v2": dict(
        id="manunicholasjacob/arc-budget-compete-v2",
        title="ARC Budget compete v2",
        hours=12.0,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4",
             "ARCB_DECODE_AUG_N": "2", "ARCB_TASK_SECONDS": "1500",
             "ARCB_CAP_ALPHA": "0", "ARCB_PASSES": "1",
             "ARCB_SELECT": "probmul",
             "ARCB_ORDER": "given", "ARCB_LIMIT": "0"},
        submission=True,
    ),
    # The reallocated configuration. Same total budget, same model, same code —
    # only the schedule differs:
    #   N_BATCH_GROUPS 4 -> 2   later decode batches were measured to add almost
    #                           no new candidate grids and no new correct ones
    #   PASSES 1 -> 3           the freed time goes to repeat passes under fresh
    #                           augmentation seeds, whose candidates are
    #                           decorrelated from the first pass's, and the
    #                           decoder votes over the pooled set
    #   pass-major ordering     every task gets pass 1 before any gets pass 2, so
    #                           running out of time drops bonus passes rather
    #                           than starving tasks
    # CAP_ALPHA stays 0: the proportional controller matters when the queue is
    # oversubscribed, and the trace says this one is not. Raise it if the private
    # test set turns out much larger than the public one.
    "submission_alloc": dict(
        id="manunicholasjacob/arc-budget-reallocated",
        title="ARC Budget: reallocated",
        hours=12.0,
        env={"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "2",
             "ARCB_TASK_SECONDS": "900", "ARCB_CAP_ALPHA": "0",
             "ARCB_PASSES": "3", "ARCB_ORDER": "given", "ARCB_LIMIT": "0"},
        submission=True,
    ),
}

SUBMIT_CELL = r'''
import os, json
from arc_loader import ArcDataset
from arc_decoder import ArcDecoder

rerun = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
BASE = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
path = os.path.join(BASE, "arc-agi_test_challenges.json" if rerun
                    else "arc-agi_evaluation_challenges.json")

data = ArcDataset.from_file(path)
if not rerun:
    data = data.load_replies(os.path.join(BASE, "arc-agi_evaluation_solutions.json"))

decoder = ArcDecoder(data.split_multi_replies(), n_guesses=2)
if os.path.isdir("/kaggle/inference_outputs"):
    decoder.load_decoded_results("/kaggle/inference_outputs")

# Selection rule. NVARC ships two and defaults to score_kgmon. Replayed offline on
# the 120-task reference trace, score_full_probmul_3 gains +1.50 credit
# (26.11% -> 27.36%, experiments/selection.py) at identical compute, because the
# vote discards correct grids it already generated. On the Kaggle leaderboard the
# gain did not transfer (29.72 kgmon vs 28.89 probmul). Neither rule was fitted
# here; picking between two published rules is a one-bit choice, not a search.
import arc_decoder
_SEL = {"kgmon": arc_decoder.score_kgmon,
        "probmul": arc_decoder.score_full_probmul_3}[os.getenv("ARCB_SELECT", "kgmon")]
print("selection rule:", os.getenv("ARCB_SELECT", "kgmon"))
submission = data.get_submission(decoder.run_selection_algo(_SEL))
with open("/kaggle/working/submission.json", "w") as f:
    json.dump(submission, f)

# structural checks: every task id present, both attempts, well-formed grids
with open(path) as f:
    ch = json.load(f)
assert set(submission) == set(ch), "task id mismatch"
for k, task in ch.items():
    assert len(submission[k]) == len(task["test"]), f"{k}: wrong test count"
    for e in submission[k]:
        for a in (e["attempt_1"], e["attempt_2"]):
            assert isinstance(a, list) and a and isinstance(a[0], list) and a[0], f"{k}: bad grid"
            assert all(len(r) == len(a[0]) for r in a), f"{k}: ragged"
            assert all(isinstance(v, int) and 0 <= v <= 9 for r in a for v in r), f"{k}: bad colour"
print("submission.json OK:", len(submission), "tasks")

if not rerun:
    print("public-eval score:", data.validate_submission(submission))
'''

TRACE_SUMMARY = r'''
import os, json, glob
import numpy as np

recs, meta = [], []
for p in sorted(glob.glob("/kaggle/working/trace/rank*.jsonl")):
    for line in open(p):
        d = json.loads(line)
        (meta if "queue_left_at_exit" in d else recs).append(d)

print(f"{len(recs)} tasks traced across {len(meta)} workers")
for m in meta:
    print(f"  rank {m['rank']}: served {m['tasks_served']}, "
          f"queue left {m['queue_left_at_exit']}, {m['worker_seconds']:.0f}s")

if recs:
    tot = np.array([r["total_seconds"] for r in recs])
    ttt = np.array([r["ttt"]["seconds"] for r in recs])
    dec = np.array([r["decode_seconds"] for r in recs])
    hit = np.array([bool(r.get("any_correct")) for r in recs])
    print(f"\nper-task seconds: mean {tot.mean():.0f}  median {np.median(tot):.0f} "
          f" p90 {np.percentile(tot,90):.0f}  max {tot.max():.0f}")
    print(f"  TTT    {ttt.mean():.0f}s ({100*ttt.sum()/tot.sum():.0f}% of total)")
    print(f"  decode {dec.mean():.0f}s ({100*dec.sum()/tot.sum():.0f}% of total)")
    print(f"tasks with a correct candidate anywhere: {hit.sum()}/{len(recs)}")
    print(f"time spent on tasks that never produced a correct candidate: "
          f"{100*tot[~hit].sum()/tot.sum():.0f}%")

# The trace is the deliverable of this run; keep it small enough to download.
with open("/kaggle/working/trace_all.json", "w") as f:
    json.dump({"records": recs, "workers": meta}, f)
print("wrote /kaggle/working/trace_all.json")
'''


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


def build(mode):
    m = MODES[mode]
    cells = [
        cell(ATTRIB),
        cell(f"import time, os\nglobal_end_time = time.time() + {m['hours']} * 3600 - 600\n"
             f"print('budget hours:', {m['hours']})"),
        cell("!pip uninstall -y tensorflow"),
    ]
    for f in ["arc_paths.py", "arc_loader.py", "arc_decoder.py",
              "arc_solver_traced.py", "starter_traced.py"]:
        body = open(os.path.join(GPU, f), encoding="utf-8").read()
        cells.append(cell(f"%%writefile {f}\n" + body))

    # Resolve the mounts before spending anything: a wrong model path otherwise
    # only shows up after unsloth has loaded, inside a worker, minutes in.
    cells.append(cell(
        "import sys; sys.path.insert(0, '/kaggle/working')\n"
        "from arc_paths import find_data, find_model, describe_inputs\n"
        "print(describe_inputs())\n"
        "print('DATA :', find_data())\n"
        "print('MODEL:', find_model())\n"
        "import torch; print('GPUs :', torch.cuda.device_count(), "
        "[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
    ))

    env = " ".join(f"{k}={v}" for k, v in m["env"].items())
    cells.append(cell(
        f"!UNSLOTH_DISABLE_STATISTICS=1 TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas "
        f"OMP_NUM_THREADS=12 {env} python starter_traced.py --end-time {{global_end_time}}"
    ))
    cells.append(cell(TRACE_SUMMARY))
    if m["submission"]:
        # the solver runs as a subprocess with these in its environment; the
        # submission cell runs in the notebook kernel and needs them too
        env_py = "\n".join(f'os.environ.setdefault("{k}", "{v}")'
                           for k, v in m["env"].items())
        cells.append(cell("import os\n" + env_py + "\n" + SUBMIT_CELL))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"language": "python", "display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4, "nbformat_minor": 4,
    }
    slug = m["id"].split("/")[1]
    out_dir = os.path.join(ROOT, "kaggle", slug)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{slug}.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    meta = {
        "id": m["id"],
        "title": m["title"],
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["arc-prize-2026-arc-agi-2"],
        "kernel_sources": ["sorokin/pip-install-unsloth-flash-patch"],
        "model_sources": ["sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"],
        # Unsloth is sharply version-sensitive. Pin the same image as the most
        # recently verified public NVARC run (mikelou1, LB 33.89, 2026-07-14)
        # rather than tracking whatever the current default image happens to be.
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:"
                        "320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868",
        "machine_shape": "NvidiaL4",
    }
    with open(os.path.join(out_dir, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote", out_dir)
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(MODES))
    build(ap.parse_args().mode)
