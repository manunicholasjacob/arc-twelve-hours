"""Build the Colab notebook that sweeps the test-time-training budget on one GPU.

Why a second machine at all. The decode budget is replayable offline — the Kaggle
trace logs candidates per decode batch, so "stop after k batches" costs nothing to
evaluate. The TTT budget is not replayable: changing the number of augmented
training samples changes the adapter, which changes every candidate downstream.
It has to be re-run per setting.

Design notes, all from measurements rather than guesses:

  * `kaggle` CLI, not kagglehub, for the downloads. The credential here is a
    `KGAT_` access token; kagglehub's documented path is KAGGLE_USERNAME +
    KAGGLE_KEY, which is a different (older) credential format. The `kaggle`
    package resolves access tokens via KAGGLE_API_TOKEN or ~/.kaggle/access_token
    (kagglesdk/kaggle_env.py), and that path is verified working.

  * One model load per *setting*, not per job. `worker()` loads a 7.3 GB
    checkpoint each call; at 60 jobs that is over an hour of pure loading.
    Feeding a whole task list through one call cuts it to one load per setting.

  * The task set is chosen so the whole matrix fits the budget, rather than
    running until the clock stops and leaving a ragged matrix. TTT cost is almost
    exactly linear in prompt length (0.1036 s/token at 128 training samples, max
    residual 13 s over a 4x range of task sizes), so the plan is accurate.
    Decode cost is *not* predictable from length (corr -0.44), so it is budgeted
    from its measured mean plus a margin.

Set `WITH_CREDENTIALS=1` in the environment to bake the user's token into the
notebook for one-click running. The default build leaves it blank, because this
repository gets open-sourced under MIT-0 and a live credential must not go into
it.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = os.path.join(ROOT, "gpu")
OUT = os.path.join(ROOT, "colab")

# Filled only when WITH_CREDENTIALS=1; never committed.
TOKEN = os.environ.get("ARCB_KAGGLE_TOKEN", "")
USERNAME = os.environ.get("ARCB_KAGGLE_USER", "manunicholasjacob")

INTRO = '''\
# ARC-AGI-2 — test-time-training budget sweep
#
# Runs on ONE GPU. A100-40GB recommended; anything with >= 20 GB works.
# Peak memory measured on L4: 13.0 GB training, 15.0 GB decoding.
# A T4 will NOT work — Turing has no native bfloat16.
#
# WHAT IT DOES
#   Runs the NVARC pipeline over a fixed set of public-evaluation tasks at
#   several test-time-training budgets, holding decode fixed, and logs full
#   telemetry. The task set is sized so the entire matrix fits the time budget.
#
# HOW TO RUN
#   Runtime -> Change runtime type -> A100 GPU, then Run All.
#   Credentials are already filled in below.
#
# OUTPUT
#   ttt_sweep.jsonl, downloaded automatically at the end. Send that file back.
#   Safe to re-run: it resumes from whatever is already in the file.
'''

CREDS = '''
import os, sys, time, json, subprocess
t_start = time.time()

# --- Kaggle credentials -------------------------------------------------------
# This is a `KGAT_` access token. The `kaggle` package reads it from
# KAGGLE_API_TOKEN or ~/.kaggle/access_token; kagglehub wants the older
# username+key pair, which is why everything below goes through the CLI.
KAGGLE_TOKEN = "%TOKEN%"
KAGGLE_USER  = "%USER%"

if not KAGGLE_TOKEN:
    try:
        from google.colab import userdata
        KAGGLE_TOKEN = userdata.get("KAGGLE_API_TOKEN")
    except Exception:
        import getpass
        KAGGLE_TOKEN = getpass.getpass("Kaggle access token (KGAT_...): ").strip()

os.environ["KAGGLE_API_TOKEN"] = KAGGLE_TOKEN
os.environ["KAGGLE_USERNAME"] = KAGGLE_USER
os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
with open(os.path.expanduser("~/.kaggle/access_token"), "w") as f:
    f.write(KAGGLE_TOKEN)
os.chmod(os.path.expanduser("~/.kaggle/access_token"), 0o600)
print("credentials set for", KAGGLE_USER)

import torch
assert torch.cuda.is_available(), "no GPU: Runtime -> Change runtime type -> GPU"
_p = torch.cuda.get_device_properties(0)
print(f"GPU: {_p.name}  {_p.total_memory/1024**3:.0f} GB  capability {_p.major}.{_p.minor}")
if _p.major < 8:
    print("!! This GPU has no native bfloat16 (needs compute capability >= 8.0).")
    print("!! Expect failures. Switch to an A100, L4, or A10.")
if _p.total_memory / 1024**3 < 20:
    print("!! Under 20 GB. Peak measured usage is 15 GB but larger tasks may OOM.")
'''

INSTALL = r'''
# Versions taken from the utility kernel the working Kaggle notebooks depend on
# (sorokin/pip-install-unsloth-flash-patch):
#
#     pip install unsloth==2025.9.7 unsloth_zoo==2025.9.9 numpy==2.2.6 ...
#
# Note what it does NOT pin: trl and transformers are left to pip. Unsloth
# code-generates wrappers around every TRL trainer at import time, so an
# incompatible trl fails during `import unsloth` with a SyntaxError inside a
# generated file. Pinning trl to a guess is how this broke the first time.
#
# Colab's default trl may be newer than unsloth 2025.9.7 expects, so rather than
# guess again, try candidates and keep the first that imports. Each probe runs in
# a subprocess: a failed `import unsloth` leaves half-initialised modules behind,
# and retrying in-process would test a poisoned interpreter.
import subprocess, sys, json

BASE = ["unsloth==2025.9.7", "unsloth_zoo==2025.9.9", "peft", "accelerate",
        "bitsandbytes", "datasets", "kaggle"]
CANDIDATES = [["trl==0.22.2"], [], ["trl==0.21.0"], ["trl==0.19.1"]]

# The probe exercises the two things that have actually broken here, not just
# `import unsloth`:
#   1. the import itself, which fails on an unexpected trl;
#   2. peft's torchao gate, which *raises* rather than returning False when a
#      stale torchao is installed. Colab ships torchao 0.10.0 and peft wants
#      >0.16.0, and the error surfaces deep inside get_peft_model — minutes in,
#      after the model has already loaded.
PROBE = (
    "import unsloth\n"
    "from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments\n"
    "import trl, transformers, torch, peft\n"
    "try:\n"
    "    from peft.import_utils import is_torchao_available\n"
    "except Exception:\n"
    "    is_torchao_available = lambda: False\n"
    "is_torchao_available()\n"
    "v = lambda m: str(getattr(m, '__version__', 'unknown'))\n"
    "print(json.dumps({'unsloth': v(unsloth), 'trl': v(trl), 'peft': v(peft),\n"
    "                  'transformers': v(transformers), 'torch': v(torch)}))\n"
).replace("json.dumps", "__import__('json').dumps")


def pip(pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   check=False, capture_output=True, text=True)


def pip_uninstall(pkgs):
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", *pkgs],
                   check=False, capture_output=True, text=True)


def probe():
    r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True)
    if r.returncode == 0:
        for line in r.stdout.strip().splitlines()[::-1]:
            if line.startswith("{"):
                return True, json.loads(line)
        return True, {}
    tail = (r.stderr or r.stdout).strip().splitlines()
    return False, "\n".join(tail[-3:])


pip(BASE)

# Remove Colab's preinstalled torchao. Nothing here uses quantized LoRA — the
# adapters are plain bf16 — and a stale torchao makes peft raise rather than
# skip its quantized dispatcher. Upgrading it instead would drag in a large
# wheel pinned against a different torch.
pip_uninstall(["torchao"])
print("removed stale torchao (unused: adapters are bf16, not quantized)")

resolved = None
for extra in CANDIDATES:
    if extra:
        print(f"trying {extra} ...", flush=True)
        pip(extra)
    ok, info = probe()
    if ok:
        resolved = info
        break
    print(f"  probe failed: {info}", flush=True)
    pip_uninstall(["torchao"])       # a reinstall may have dragged it back in

assert resolved is not None, (
    "no working unsloth/trl combination found. Report the messages above; "
    "do not start the sweep, it will fail on the first task.")
print("\nworking combination:")
for k, v in resolved.items():
    print(f"  {k:<14} {v}")

# Import unsloth here, before anything pulls in transformers. Unsloth patches
# transformers on import and warns (correctly) if it arrives second.
import unsloth  # noqa: F401,E402
'''

FETCH = r'''
import os, glob, subprocess, json

DATA_DIR  = "/content/arc_data"
MODEL_DIR = "/content/arc_model"

def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        raise RuntimeError(f"failed: {cmd}")
    return r.stdout

# --- competition data (small) -------------------------------------------------
if not glob.glob(os.path.join(DATA_DIR, "arc-agi_evaluation_challenges.json")):
    os.makedirs(DATA_DIR, exist_ok=True)
    sh(f"kaggle competitions download -c arc-prize-2026-arc-agi-2 -p {DATA_DIR}")
    sh(f"cd {DATA_DIR} && unzip -o -q '*.zip'")
print("data:", sorted(os.listdir(DATA_DIR)))

# --- model (7.3 GB, two safetensors shards) -----------------------------------
def model_ok(d):
    return (os.path.exists(os.path.join(d, "config.json"))
            and glob.glob(os.path.join(d, "**", "*.safetensors"), recursive=True))

if not model_ok(MODEL_DIR):
    os.makedirs(MODEL_DIR, exist_ok=True)
    sh("kaggle models instances versions download "
       f"sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1 -p {MODEL_DIR} --untar")
    # --untar layout varies by CLI version; normalise to the dir holding config.json
    hits = glob.glob(os.path.join(MODEL_DIR, "**", "config.json"), recursive=True)
    if hits and os.path.dirname(hits[0]) != MODEL_DIR:
        MODEL_DIR = os.path.dirname(hits[0])
assert model_ok(MODEL_DIR), f"model not usable at {MODEL_DIR}"
print("model:", MODEL_DIR, sorted(os.listdir(MODEL_DIR))[:8])

os.environ["ARCB_DATA"]  = DATA_DIR
os.environ["ARCB_MODEL"] = MODEL_DIR
os.environ["ARCB_INPUT_ROOT"] = "/content"
'''

PLAN = r'''
import numpy as np, json, os, sys
sys.path.insert(0, "/content")

# ---- what to sweep -----------------------------------------------------------
# ARCB_N_TRAIN_AUG counts colour permutations. ArcDataset.augment crosses each
# with transpose and three rotations, so the number of gradient steps is 8x this:
# the knob is 8x coarser than its name suggests.
TTT_SETTINGS   = [2, 4, 8, 16, 32]     # -> 16, 32, 64, 128, 256 training samples
N_BATCH_GROUPS = 1                      # decode held fixed and minimal
BUDGET_HOURS   = float(os.environ.get("SWEEP_HOURS", "3.4"))
OUT_PATH       = "/content/ttt_sweep.jsonl"
POOL_FRACTION  = 0.75                   # draw from the shortest 75% of eval tasks
# Optional override: once the Kaggle trace identifies tasks sitting near the
# decision boundary at the default setting, listing them here concentrates the
# sweep where changing the budget can actually flip an outcome.
SWEEP_KEYS     = []

# 16 is the standard setting, so the ladder deliberately brackets it: two points
# below, one at, one above. Without a point above 16 the sweep cannot say whether
# the standard configuration is already past the knee, which is the question.

# ---- cost model, fitted on the Kaggle L4 trace -------------------------------
#   TTT seconds ~= 0.000809 * prompt_tokens * n_training_samples   (max resid 13 s
#     over a 4x range of task sizes -- TTT cost is essentially exactly predictable)
#   decode is NOT predictable from prompt length (corr -0.44), so it is budgeted
#     from its measured mean with a margin
TTT_S_PER_TOK_SAMPLE = 0.000809
DECODE_S_PER_GROUP   = 53.0
DECODE_MARGIN        = 1.5
TRUTH_SCORE_S        = 12.0            # the ground-truth NLL diagnostic
LOAD_S               = 110.0           # one 7.3 GB checkpoint load per setting

from transformers import AutoTokenizer
from arc_loader import ArcDataset, QwenFormatter

tok = AutoTokenizer.from_pretrained(os.environ["ARCB_MODEL"], local_files_only=True)
fmt = QwenFormatter(tokenizer=tok)
ds  = ArcDataset.from_file(os.path.join(os.environ["ARCB_DATA"],
                                        "arc-agi_evaluation_challenges.json"))

# exact prompt length per task, not an estimate from grid area
lengths = {}
for k in ds.keys:
    lengths[k] = len(tok.encode(ds.get(k, fmt)["text"]))
ordered = sorted(lengths, key=lengths.get)
print(f"prompt tokens across {len(ordered)} eval tasks: "
      f"min {lengths[ordered[0]]}, median {lengths[ordered[len(ordered)//2]]}, "
      f"max {lengths[ordered[-1]]}")

def cost(k, aug):
    return (TTT_S_PER_TOK_SAMPLE * lengths[k] * 8 * aug
            + DECODE_S_PER_GROUP * N_BATCH_GROUPS * DECODE_MARGIN
            + TRUTH_SCORE_S)

# Choose the largest size-stratified task set whose FULL matrix fits the budget.
# A complete matrix matters: the comparison across settings is paired, and a
# ragged one would confound the setting with which tasks happened to finish.
# The cost model was fitted on Kaggle L4s. An A100 is roughly 2-3x faster for
# bf16 training, so planning at L4 speed would size the sweep for half the GPU
# and hand back an hour of unused A100. Plan optimistically instead and let the
# run trim the task list from *observed* speed if the hardware turns out slower.
SPEED_GUESS = float(os.environ.get("SPEED_GUESS", "2.0"))
budget_s = (BUDGET_HOURS * 3600 - LOAD_S * len(TTT_SETTINGS)) * SPEED_GUESS
if SWEEP_KEYS:
    KEYS = [k for k in SWEEP_KEYS if k in lengths]
    print(f"using {len(KEYS)} explicitly listed tasks")
else:
    # Long tasks cost proportionally more TTT and would crowd out the sample, so
    # draw from the shortest POOL_FRACTION and stratify evenly across that range.
    pool = ordered[:max(4, int(len(ordered) * POOL_FRACTION))]
    KEYS = []
    for n in range(2, 61):
        idx  = np.linspace(0, len(pool) - 1, n).astype(int)
        cand = [pool[i] for i in idx]
        est  = sum(cost(k, a) for a in TTT_SETTINGS for k in cand)
        if est > budget_s:
            break
        KEYS = cand

est = sum(cost(k, a) for a in TTT_SETTINGS for k in KEYS)
load = LOAD_S * len(TTT_SETTINGS)
print(f"\nplan: {len(KEYS)} tasks x {len(TTT_SETTINGS)} settings = "
      f"{len(KEYS)*len(TTT_SETTINGS)} runs, budget {BUDGET_HOURS} h")
print(f"  at L4 speed        {(est + load)/3600:>5.2f} h")
print(f"  at {SPEED_GUESS:.1f}x (A100)     {(est/SPEED_GUESS + load)/3600:>5.2f} h   <- planned for this")
for a in TTT_SETTINGS:
    print(f"    aug={a:>3} ({8*a:>3} samples): "
          f"{sum(cost(k,a) for k in KEYS)/SPEED_GUESS/60:>6.0f} min")
print("\nThe run re-measures speed after each setting and trims the task list if\n"
      "the hardware is slower than assumed, so it cannot overrun the budget.")
assert KEYS, "budget too small for even 2 tasks; raise SWEEP_HOURS"
'''

RUN = r'''
import os, sys, json, time, gc, importlib
import torch

end_time = t_start + BUDGET_HOURS * 3600

os.environ["ARCB_N_BATCH_GROUPS"] = str(N_BATCH_GROUPS)
os.environ["ARCB_TASK_SECONDS"]   = "2400"    # cap should not bind in a sweep
os.environ["ARCB_CAP_ALPHA"]      = "0"
os.environ["ARCB_PASSES"]         = "1"
os.environ["ARCB_GPUS"]           = "1"
os.environ["ARCB_SCORE_TRUTH"]    = "1"   # continuous outcome; needs published solutions
os.environ["ARCB_OUTPUTS"]        = "/content/inference_outputs"


class ListQueue:
    """worker() expects a multiprocessing queue; this feeds it a fixed list."""
    def __init__(self, items):
        self.q = list(items)
    def empty(self):
        return not self.q
    def get(self):
        return self.q.pop(0) if self.q else None
    def qsize(self):
        return len(self.q)


def already_done():
    d = set()
    if os.path.exists(OUT_PATH):
        for line in open(OUT_PATH):
            try:
                r = json.loads(line)
                if "error" not in r:
                    d.add((r.get("sweep_aug"), r.get("key")))
            except Exception:
                pass
    return d

done = already_done()
print(f"resuming: {len(done)} runs already recorded")

# --- live recalibration -------------------------------------------------------
# Refit the two cost constants from what this machine actually did, then check
# the remaining settings still fit. If they do not, drop the longest tasks until
# they do. Trimming is announced, never silent: a quietly truncated matrix would
# read as full coverage in the results.
obs_ttt, obs_other = [], []


def refit():
    """Cost constants from this machine, falling back to the planning guess.

    The fallback divides by SPEED_GUESS rather than using the raw L4 fit. Without
    that, the very first trim — which happens before a single task has run — would
    evaluate the optimistic plan at pessimistic L4 speed and immediately throw the
    extra tasks away, leaving the A100 half idle for the whole sweep.
    """
    ttt_s = TTT_S_PER_TOK_SAMPLE / SPEED_GUESS
    if len(obs_ttt) >= 3:
        num = sum(sec for _, _, sec in obs_ttt)
        den = sum(tokn * samp for tokn, samp, _ in obs_ttt)
        if den > 0:
            ttt_s = num / den
    other = (float(np.median(obs_other)) if len(obs_other) >= 3
             else (DECODE_S_PER_GROUP * N_BATCH_GROUPS * DECODE_MARGIN
                   + TRUTH_SCORE_S) / SPEED_GUESS)
    return ttt_s, other


def fit_to_budget(keys, remaining_settings, now):
    ttt_s, other = refit()
    left = end_time - now - LOAD_S * len(remaining_settings)
    keys = list(keys)
    while keys:
        need = sum(ttt_s * lengths[k] * 8 * a + other
                   for a in remaining_settings for k in keys)
        if need <= left:
            return keys, need, ttt_s
        keys.remove(max(keys, key=lambda k: lengths[k]))   # drop the priciest
    return keys, 0.0, ttt_s


for si, aug in enumerate(sorted(TTT_SETTINGS)):
    remaining = sorted(TTT_SETTINGS)[si:]
    KEYS, need, ttt_s = fit_to_budget(KEYS, remaining, time.time())
    if not KEYS:
        print("no task fits the remaining budget; stopping cleanly")
        break
    print(f"\n[plan] measured TTT {ttt_s*1000:.3f} ms per token-sample "
          f"({TTT_S_PER_TOK_SAMPLE/ttt_s:.2f}x the L4 fit); "
          f"{len(KEYS)} tasks, {need/3600:.2f} h for settings {remaining}")

    todo = [k for k in KEYS if (aug, k) not in done]
    if not todo:
        print(f"aug={aug}: already complete")
        continue
    if time.time() > end_time:
        print("budget exhausted before aug=%d; stopping cleanly" % aug)
        break

    os.environ["ARCB_N_TRAIN_AUG"] = str(aug)
    trace_dir = f"/content/trace/aug{aug}"
    os.environ["ARCB_TRACE"] = trace_dir
    os.makedirs(trace_dir, exist_ok=True)

    # config is read at import time, so reload the module for each setting.
    # One worker() call per setting means ONE checkpoint load per setting rather
    # than one per task.
    for m in ("arc_solver_traced",):
        sys.modules.pop(m, None)
    import arc_solver_traced as S

    print(f"\n=== aug={aug}  ({8*aug} training samples)  {len(todo)} tasks  "
          f"{(end_time-time.time())/60:.0f} min left ===", flush=True)
    try:
        S.worker(0, ListQueue(todo + [None]), end_time)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"  setting aug={aug} aborted: {type(e).__name__}: {e}", flush=True)
    finally:
        gc.collect(); torch.cuda.empty_cache()

    src = os.path.join(trace_dir, "rank0.jsonl")
    if os.path.exists(src):
        with open(OUT_PATH, "a") as out:
            for line in open(src):
                r = json.loads(line)
                if "key" not in r or "ttt" not in r:
                    continue
                r["sweep_aug"] = aug
                out.write(json.dumps(r) + "\n")
                done.add((aug, r["key"]))
                # feed the observation back into the cost model
                obs_ttt.append((r["ttt"]["prompt_tokens"], r["ttt"]["n_samples"],
                                r["ttt"]["seconds"]))
                obs_other.append(max(0.0, r["total_seconds"] - r["ttt"]["seconds"]))
        os.remove(src)
    print(f"  aug={aug} done, elapsed {(time.time()-t_start)/3600:.2f} h, "
          f"{(end_time-time.time())/3600:.2f} h left", flush=True)

    # Sanity gate after the first setting. Colab runs without the flash-attention
    # wheel and the qwen3 attention patch that the Kaggle environment applies, so
    # the decode path is not byte-identical to the one measured there. If that
    # difference broke decoding, every task would produce zero candidates — and
    # without this check the run would spend three hours producing nothing.
    if si == 0:
        fresh = []
        if os.path.exists(OUT_PATH):
            fresh = [r for r in (json.loads(l) for l in open(OUT_PATH))
                     if r.get("sweep_aug") == aug]
        if not fresh:
            raise RuntimeError(
                "The first setting produced no records at all, so the solver never "
                "completed a task. The real cause is in the traceback above this "
                "line. Stopping rather than burning the remaining budget.")
        n_cand = sum(r.get("screen_final", {}).get("n_cand", 0) for r in fresh)
        n_nll = sum(1 for r in fresh if r.get("truth_nll", {}).get("mean") is not None)
        print(f"  [check] {len(fresh)} tasks completed, {n_cand} candidates, "
              f"{n_nll} with a ground-truth score")
        if n_cand == 0 and n_nll == 0:
            raise RuntimeError(
                "Tasks completed but produced neither candidates nor ground-truth "
                "scores, so the decode path is broken. Stopping rather than "
                "burning the remaining budget. Send the output above.")

print(f"\nFINISHED in {(time.time()-t_start)/3600:.2f} h "
      f"({len(KEYS)} tasks survived to the final setting)")
'''

SUMMARY = r'''
import json, os
import numpy as np
from collections import defaultdict

recs = [json.loads(l) for l in open(OUT_PATH)] if os.path.exists(OUT_PATH) else []
good = [r for r in recs if "error" not in r and "ttt" in r]
print(f"{len(recs)} records, {len(good)} usable, {len(recs)-len(good)} failed")

by = defaultdict(list)
for r in good:
    by[r["sweep_aug"]].append(r)

# only tasks present at EVERY setting, so the comparison is paired
common = set.intersection(*[{r["key"] for r in v} for v in by.values()]) if by else set()
print(f"{len(common)} tasks present at all {len(by)} settings (paired comparison)\n")

print("PRIMARY READOUT: mean negative log-likelihood of the *correct* grid under")
print("the adapted model. Lower is better. Continuous, so it is readable at n~10,")
print("unlike the binary solve rate.")
print()
print(f"{'aug':>5} {'samples':>8} {'TTT s':>8} {'total s':>9} {'train loss':>11} "
      f"{'truth NLL':>10} {'best NLL':>9} {'solved':>8}")
for aug in sorted(by):
    rs = [r for r in by[aug] if r["key"] in common]
    if not rs:
        continue
    ttt  = np.mean([r["ttt"]["seconds"] for r in rs])
    tot  = np.mean([r["total_seconds"] for r in rs])
    loss = np.median([r["ttt"]["train_loss"] for r in rs])
    nlls = [r["truth_nll"]["mean"] for r in rs if r.get("truth_nll", {}).get("mean") is not None]
    best = [r["truth_nll"]["best"] for r in rs if r.get("truth_nll", {}).get("best") is not None]
    hit  = np.mean([bool(r.get("any_correct")) for r in rs])
    print(f"{aug:>5} {8*aug:>8} {ttt:>8.0f} {tot:>9.0f} {loss:>11.4f} "
          f"{np.mean(nlls) if nlls else float('nan'):>10.2f} "
          f"{np.mean(best) if best else float('nan'):>9.2f} {100*hit:>7.0f}%")

# paired per-task NLL, which is where the signal actually lives
print()
print("per-task truth NLL by setting (paired):")
hdr = "".join(f"{a:>9}" for a in sorted(by))
print(f"  {'task':<10}{hdr}")
for k in sorted(common):
    row = ""
    for a in sorted(by):
        v = next((r["truth_nll"]["mean"] for r in by[a]
                  if r["key"] == k and r.get("truth_nll", {}).get("mean") is not None), None)
        row += f"{v:>9.2f}" if v is not None else f"{'-':>9}"
    print(f"  {k:<10}{row}")

print("\nper-task detail (1 = a correct candidate was produced):")
for k in sorted(common):
    row = "".join("1" if any(r["key"] == k and r.get("any_correct") for r in by[a]) else "."
                  for a in sorted(by))
    print(f"  {k}  {row}   settings {sorted(by)}")

try:
    from google.colab import files
    files.download(OUT_PATH)
except Exception as e:
    print("download manually from the file browser:", OUT_PATH, e)
'''


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


def main():
    creds = CREDS.replace("%TOKEN%", TOKEN).replace("%USER%", USERNAME)
    cells = [cell(INTRO), cell(creds), cell(INSTALL), cell(FETCH)]
    for f in ["arc_paths.py", "arc_loader.py", "arc_decoder.py", "arc_solver_traced.py"]:
        body = open(os.path.join(GPU, f), encoding="utf-8").read()
        cells.append(cell(f"%%writefile /content/{f}\n" + body))
    cells += [cell(PLAN), cell(RUN), cell(SUMMARY)]

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 0,
    }
    os.makedirs(OUT, exist_ok=True)
    name = "arc_ttt_sweep_colab_KEYED.ipynb" if TOKEN else "arc_ttt_sweep_colab.ipynb"
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", p, "(credentials embedded)" if TOKEN else "(no credentials)")


if __name__ == "__main__":
    main()
