"""Build the two E2 Kaggle notebooks (PREREGISTRATION_3.md and the E2 addendum).

Same instrumented solver as the August reference run (gpu/, functionally identical on the
unstaged path; see prereg/E2_ADDENDUM.md), same 120 public evaluation tasks in the logged order,
kgmon selection, trace mode only (no submission.json, no leaderboard submission).

    python src/build_e2_notebooks.py
    kaggle kernels push -p kaggle/arc-ttc-e2-nominal
    kaggle kernels push -p kaggle/arc-ttc-e2-controller
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = os.path.join(HERE, "gpu")

SHARE = 250.0                       # seconds per task, B/N
N_TASKS = 120
WORKERS = 4
D_SECONDS = SHARE * N_TASKS / WORKERS   # 7500 s of solver time per worker
LOAD_ALLOWANCE = 240.0              # staggered model load; actual per-worker budget is
                                    # recovered from each worker's first time_left record

COMMON = {"ARCB_N_TRAIN_AUG": "16", "ARCB_N_BATCH_GROUPS": "4", "ARCB_DECODE_AUG_N": "2",
          "ARCB_PASSES": "1", "ARCB_ORDER": "given", "ARCB_LIMIT": "0", "ARCB_SELECT": "kgmon",
          "ARCB_STAGE1_AUG": "0", "ARCB_LR_SCHED": "cosine"}

ARMS = {
    "arc-ttc-e2-nominal": dict(
        title="arc-ttc-e2-nominal",
        env={**COMMON, "ARCB_TASK_SECONDS": f"{1.67 * SHARE:.1f}", "ARCB_CAP_ALPHA": "0"}),
    "arc-ttc-e2-controller": dict(
        title="arc-ttc-e2-controller",
        env={**COMMON, "ARCB_TASK_SECONDS": f"{1.67 * SHARE:.1f}", "ARCB_CAP_ALPHA": "0.8",
             "ARCB_CAP_MIN": "120", "ARCB_CAP_MAX": "1800"}),
}

HEADER = '''\
# Pre-registered E2 arm (private). Solver core: NVARC, ARC Prize 2025 winning solution
# (I. Sorokin, J.-F. Puget; Apache 2.0), reproduced unchanged. Added: per-task telemetry and a
# per-task cap policy. Trace mode on the 120 public evaluation tasks; no submission.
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
    print(m)
if recs:
    tot = np.array([r["total_seconds"] for r in recs])
    hit = np.array([bool(r.get("any_correct")) for r in recs])
    print(f"per-task seconds mean {tot.mean():.0f}; tasks with a correct candidate {hit.sum()}/{len(recs)}")
with open("/kaggle/working/trace_all.json", "w") as f:
    json.dump({"records": recs, "workers": meta}, f)
print("wrote /kaggle/working/trace_all.json")
'''


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


def build(slug, arm):
    cells = [cell(HEADER), cell("!pip uninstall -y tensorflow")]
    for f in ["arc_paths.py", "arc_loader.py", "arc_decoder.py",
              "arc_solver_traced.py", "starter_traced.py"]:
        cells.append(cell(f"%%writefile {f}\n" + open(os.path.join(GPU, f), encoding="utf-8").read()))
    cells.append(cell(
        "import sys; sys.path.insert(0, '/kaggle/working')\n"
        "from arc_paths import find_data, find_model, describe_inputs\n"
        "print(describe_inputs()); print('DATA :', find_data()); print('MODEL:', find_model())\n"
        "import torch; print('GPUs :', torch.cuda.device_count(), "
        "[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"))
    env = " ".join(f"{k}={v}" for k, v in arm["env"].items())
    cells.append(cell(
        "import time\n"
        f"global_end_time = time.time() + {D_SECONDS} + {LOAD_ALLOWANCE}\n"
        f"print('solver deadline in', {D_SECONDS} + {LOAD_ALLOWANCE}, 's')"))
    cells.append(cell(
        f"!UNSLOTH_DISABLE_STATISTICS=1 TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas "
        f"OMP_NUM_THREADS=12 {env} python starter_traced.py --end-time {{global_end_time}}"))
    cells.append(cell(TRACE_SUMMARY))
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"language": "python", "display_name": "Python 3",
                                      "name": "python3"},
                       "language_info": {"name": "python", "version": "3.10.12"}},
          "nbformat": 4, "nbformat_minor": 4}
    out = os.path.join(HERE, "kaggle", slug)
    os.makedirs(out, exist_ok=True)
    json.dump(nb, open(os.path.join(out, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    meta = {"id": f"manunicholasjacob/{slug}", "title": arm["title"], "code_file": f"{slug}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [], "competition_sources": ["arc-prize-2026-arc-agi-2"],
            "kernel_sources": ["sorokin/pip-install-unsloth-flash-patch"],
            "model_sources": ["sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"],
            "docker_image": "gcr.io/kaggle-private-byod/python@sha256:"
                            "320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868",
            "machine_shape": "NvidiaL4"}
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
    print("wrote", out, arm["env"]["ARCB_CAP_ALPHA"], arm["env"]["ARCB_TASK_SECONDS"])


if __name__ == "__main__":
    for slug, arm in ARMS.items():
        build(slug, arm)
