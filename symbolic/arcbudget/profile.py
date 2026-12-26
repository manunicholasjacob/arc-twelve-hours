"""Per-task cost profiling.

The search is deterministic and monotone in its budget: running with cap c
produces exactly the prefix of the run with cap C > c. So a single deep run per
task records the *whole* accuracy-vs-budget curve for that task — every hit is
stamped with the expansion count at which it was found, and any smaller budget
can be replayed exactly by truncating the ladder.

That property is what makes the allocation study affordable. One pass over the
split buys every budget setting, instead of one pass per setting.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import numpy as np
from dataclasses import dataclass, asdict, field

from .core import to_grid, ghash
from .search import Budget, search, two_attempts
from .harness import load_split, task_arrays, leave_one_out


def _hex(g):
    """Grids are stored as hashes, not as cells. The replay only compares them for equality."""
    return hashlib.sha256(ghash(g)).hexdigest()[:16]


@dataclass
class Profile:
    task_id: str
    n_demo: int
    n_test: int
    # --- outcome
    ladder: list = field(default_factory=list)   # [{cost, program, tail, preds:[hash], correct:[bool]}]
    truth: list = field(default_factory=list)    # [hash] per test input, when labels exist
    # --- cost
    used: int = 0
    seconds: float = 0.0
    states_seen: int = 0
    stopped: str = ""
    # --- label-free features, all computable at test time
    feat: dict = field(default_factory=dict)
    progress: list = field(default_factory=list)   # [(cost, best_partial, shape_matches)]
    best_partial: float = 0.0
    best_shape_match: int = 0
    loo_score: float | None = None
    loo_cost: int = 0
    loo_seconds: float = 0.0


def label_free_features(demo_in, demo_out, test_in):
    """Everything here is computable before any answer is known."""
    same_shape = all(a.shape == b.shape for a, b in zip(demo_in, demo_out))
    ratios = set()
    for a, b in zip(demo_in, demo_out):
        ratios.add((b.shape[0] / a.shape[0], b.shape[1] / a.shape[1]))
    out_shapes = set(b.shape for b in demo_out)
    in_cols = set()
    out_cols = set()
    for a in demo_in:
        in_cols |= set(int(v) for v in np.unique(a))
    for b in demo_out:
        out_cols |= set(int(v) for v in np.unique(b))
    areas_in = [a.size for a in demo_in]
    areas_out = [b.size for b in demo_out]
    return {
        "n_demo": len(demo_in),
        "n_test": len(test_in),
        "same_shape_all": bool(same_shape),
        "const_ratio": bool(len(ratios) == 1),
        "const_out_shape": bool(len(out_shapes) == 1),
        "n_in_colours": len(in_cols),
        "n_out_colours": len(out_cols),
        "new_colours_in_out": len(out_cols - in_cols),
        "mean_in_area": float(np.mean(areas_in)),
        "max_in_area": int(max(areas_in)),
        "mean_out_area": float(np.mean(areas_out)),
        "area_growth": float(np.mean(areas_out) / np.mean(areas_in)),
        "mean_test_area": float(np.mean([t.size for t in test_in])),
    }


def profile_task(task_id, task, cap, seconds, max_depth=3, solution=None,
                 loo_cap=2000, loo_seconds=6.0, max_hits=12):
    demo_in, demo_out, test_in = task_arrays(task)
    b = Budget(cap, seconds)
    r = search(demo_in, demo_out, test_in, b, max_depth=max_depth, max_hits=max_hits)

    truth = [_hex(to_grid(t)) for t in solution] if solution is not None else []

    ladder = []
    for h in r.hits:
        preds = [_hex(p) if p is not None else None for p in h.preds]
        corr = [bool(truth and p == truth[i]) for i, p in enumerate(preds)]
        ladder.append({
            "cost": h.cost,
            "program": list(h.program),
            "tail": h.tail,
            "preds": preds,
            "correct": corr,
        })

    t0 = time.perf_counter()
    loo, lcost = leave_one_out(demo_in, demo_out, loo_cap, max_depth, seconds=loo_seconds)
    lsec = time.perf_counter() - t0

    return Profile(
        task_id=task_id,
        n_demo=len(demo_in),
        n_test=len(test_in),
        ladder=ladder,
        truth=truth,
        used=r.used,
        seconds=r.seconds,
        states_seen=r.states_seen,
        stopped=r.stopped,
        feat=label_free_features(demo_in, demo_out, test_in),
        progress=[list(x) for x in r.progress],
        best_partial=r.best_partial,
        best_shape_match=r.best_shape_match,
        loo_score=loo,
        loo_cost=lcost,
        loo_seconds=lsec,
    )


def profile_split(data_dir, split, cap, seconds, max_depth=3, limit=None,
                  out_json=None, verbose=True):
    ch, sol = load_split(data_dir, split)
    keys = list(ch.keys())
    if limit:
        keys = keys[:limit]
    profs = []
    t0 = time.time()
    for i, k in enumerate(keys):
        p = profile_task(k, ch[k], cap, seconds, max_depth,
                         solution=sol[k] if sol else None)
        profs.append(p)
        if verbose and (i + 1) % 10 == 0:
            solved = sum(1 for q in profs for h in q.ladder[:1] for c in h["correct"] if c)
            print(f"  {i+1}/{len(keys)} elapsed={time.time()-t0:.0f}s "
                  f"any-hit={sum(1 for q in profs if q.ladder)}", flush=True)
    if out_json:
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w") as f:
            json.dump([asdict(p) for p in profs], f)
    if verbose:
        print(f"profiled {len(profs)} tasks in {time.time()-t0:.0f}s -> {out_json}")
    return profs


# ---------------------------------------------------------------- replay

def score_at_budget(prof: dict, cap: int) -> tuple[int, int]:
    """Replay this task's outcome had the cap been `cap`. Returns (correct, total)."""
    ladder = [h for h in prof["ladder"] if h["cost"] <= cap]
    truth = prof["truth"]
    if not truth:
        return 0, prof["n_test"]
    ok = 0
    for i in range(prof["n_test"]):
        picked = []
        for h in ladder:
            p = h["preds"][i]
            if p is not None and p not in picked:
                picked.append(p)
            if len(picked) == 2:
                break
        if truth[i] in picked[:2]:
            ok += 1
    return ok, prof["n_test"]


def cost_at_budget(prof: dict, cap: int) -> int:
    """Expansions actually consumed under cap `cap`.

    The search stops early when it collects enough hits, so a generous cap is not
    always fully spent — that early exit is itself part of the allocation story.
    """
    return min(cap, prof["used"])


def first_solve_cost(prof: dict) -> int | None:
    """Smallest cap at which this task is answered correctly, or None."""
    if not prof["truth"]:
        return None
    costs = sorted(set(h["cost"] for h in prof["ladder"]))
    for c in costs:
        ok, tot = score_at_budget(prof, c)
        if ok == tot:
            return c
    return None
