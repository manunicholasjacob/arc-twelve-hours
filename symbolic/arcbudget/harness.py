"""Evaluation harness: runs the searcher over a split and records a trace.

The trace is the point of this file. For every task we log not just whether we
got it right but the whole shape of the attempt: how much budget was spent, when
the first demonstration-consistent program appeared, how many mutually
inconsistent programs survived, and what a leave-one-out check on the
demonstrations says. All of that is available *without* the answer, which is what
makes it usable as an allocation signal at test time.
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
from dataclasses import dataclass, asdict, field

from .core import to_grid, to_list, ghash
from .search import Budget, search, two_attempts


def load_split(data_dir, split):
    ch = json.load(open(os.path.join(data_dir, f"arc-agi_{split}_challenges.json")))
    sol_path = os.path.join(data_dir, f"arc-agi_{split}_solutions.json")
    sol = json.load(open(sol_path)) if os.path.exists(sol_path) else None
    return ch, sol


def task_arrays(task):
    demo_in = [to_grid(p["input"]) for p in task["train"]]
    demo_out = [to_grid(p["output"]) for p in task["train"]]
    test_in = [to_grid(p["input"]) for p in task["test"]]
    return demo_in, demo_out, test_in


@dataclass
class TaskTrace:
    task_id: str
    n_demo: int
    n_test: int
    budget_cap: int
    used: int
    seconds: float
    states_seen: int
    depth_reached: int
    stopped: str
    n_hits: int
    first_cost: int | None            # budget at which the first hit appeared
    n_distinct_preds: list            # per test input: how many different answers survive
    loo_score: float | None           # leave-one-out demo agreement, label-free
    loo_cost: int                     # budget spent on the LOO probe
    correct: list = field(default_factory=list)   # per test input, needs labels
    hit_programs: list = field(default_factory=list)


def leave_one_out(demo_in, demo_out, cap, max_depth, seconds=None):
    """Label-free difficulty probe.

    Hold out one demonstration pair, search on the rest, and ask whether the
    resulting program reproduces the held-out pair. This is exactly the
    quantity a solver can compute before it has any idea what the test answer
    is, and it is the signal the allocation policy will be built on.

    Returns (agreement in [0,1], expansions spent).
    """
    n = len(demo_in)
    if n < 2:
        return None, 0
    agree = 0
    spent = 0
    for k in range(n):
        di = [g for i, g in enumerate(demo_in) if i != k]
        do = [g for i, g in enumerate(demo_out) if i != k]
        b = Budget(cap, seconds)
        r = search(di, do, [demo_in[k]], b, max_depth=max_depth, max_hits=4)
        spent += r.used
        if r.hits:
            preds = two_attempts(r.hits, 1)[0]
            if any(p.shape == demo_out[k].shape and np.array_equal(p, demo_out[k]) for p in preds):
                agree += 1
    return agree / n, spent


def run_task(task_id, task, cap, max_depth=3, seconds=None, solution=None,
             do_loo=True, loo_frac=0.25):
    demo_in, demo_out, test_in = task_arrays(task)
    b = Budget(cap, seconds)
    r = search(demo_in, demo_out, test_in, b, max_depth=max_depth)
    att = two_attempts(r.hits, len(test_in))

    distinct = []
    for i in range(len(test_in)):
        keys = set()
        for h in r.hits:
            if h.preds[i] is not None:
                keys.add(ghash(h.preds[i]))
        distinct.append(len(keys))

    loo, loo_cost = (None, 0)
    if do_loo:
        loo, loo_cost = leave_one_out(
            demo_in, demo_out, max(1, int(cap * loo_frac)), max_depth,
            seconds=None if seconds is None else seconds * loo_frac,
        )

    correct = []
    if solution is not None:
        for i, truth in enumerate(solution):
            t = to_grid(truth)
            correct.append(bool(any(
                p.shape == t.shape and np.array_equal(p, t) for p in att[i]
            )))

    tr = TaskTrace(
        task_id=task_id,
        n_demo=len(demo_in),
        n_test=len(test_in),
        budget_cap=cap,
        used=r.used,
        seconds=r.seconds,
        states_seen=r.states_seen,
        depth_reached=r.depth_reached,
        stopped=r.stopped,
        n_hits=len(r.hits),
        first_cost=r.first_cost,
        n_distinct_preds=distinct,
        loo_score=loo,
        loo_cost=loo_cost,
        correct=correct,
        hit_programs=[list(h.program) + ([h.tail] if h.tail else []) for h in r.hits[:8]],
    )
    return tr, att


def run_split(data_dir, split, cap, max_depth=3, seconds=None, limit=None,
              do_loo=True, verbose=True, out_json=None):
    ch, sol = load_split(data_dir, split)
    keys = list(ch.keys())
    if limit:
        keys = keys[:limit]
    traces = []
    submission = {}
    t0 = time.time()
    n_out = 0
    n_ok = 0
    for i, k in enumerate(keys):
        s = sol[k] if sol else None
        tr, att = run_task(k, ch[k], cap, max_depth, seconds, s, do_loo=do_loo)
        traces.append(tr)
        submission[k] = [
            {"attempt_1": to_list(a[0]), "attempt_2": to_list(a[1])} for a in att
        ]
        n_out += tr.n_test
        n_ok += sum(tr.correct)
        if verbose and (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(keys)}  solved {n_ok}/{n_out} = {n_ok/max(1,n_out):.3f}"
                  f"  elapsed {time.time()-t0:.0f}s", flush=True)
    if verbose:
        print(f"DONE {split} cap={cap} depth={max_depth}: "
              f"{n_ok}/{n_out} = {n_ok/max(1,n_out):.4f} in {time.time()-t0:.0f}s")
    if out_json:
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w") as f:
            json.dump([asdict(t) for t in traces], f)
    return traces, submission
