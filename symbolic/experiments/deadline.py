"""Allocation under a global deadline.

The first pass at this modelled a budget that is always exactly consumed. That is
not what the deployed systems do. NVARC — and the CPU notebook here, and every
Kaggle code submission — has a *hard wall-clock deadline* and a queue of tasks. A
per-task cap that is too generous does not merely waste compute; it means the
tail of the queue is never reached at all and scores zero.

That changes the question. Under a deadline, three levers are available that need
no predictive signal whatsoever:

  cap          how much any single task may consume before being abandoned;
  widening     one cheap pass over everything, then progressively larger passes
               over whatever has not yet produced an answer;
  order        which tasks are attempted first, since the tail may not be reached.

All three are measured here against the oracle, which knows each task's solve cost
in advance and is included only to bound what is on the table.

Everything a policy is allowed to condition on is observable at run time: whether
the search has terminated, whether it has produced a demonstration-consistent
program, and static properties of the task statement. Ground truth is used only
to score the outcome.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arcbudget.profile import score_at_budget


class Task:
    def __init__(self, p):
        self.id = p["task_id"]
        self.n_test = p["n_test"]
        self.used = max(1, p["used"])            # cost of running to natural termination
        self.hit_costs = sorted(h["cost"] for h in p["ladder"])
        self.prof = p
        f = p.get("feat", {})
        # realizable ordering proxy: statement size, known before any compute
        self.area = f.get("mean_in_area", 0.0) * f.get("n_demo", 1)
        self._cache = {}

    # ---- observable at run time -------------------------------------------
    def terminated_by(self, cap):
        return self.used <= cap

    def has_hit_by(self, cap):
        return bool(self.hit_costs) and self.hit_costs[0] <= cap

    def cost(self, cap):
        return min(cap, self.used)

    # ---- ground truth, for scoring only -----------------------------------
    def credit(self, cap):
        """Fraction of this task's test outputs answered correctly at cap."""
        if cap not in self._cache:
            ok, tot = score_at_budget(self.prof, cap)
            self._cache[cap] = ok / tot if tot else 0.0
        return self._cache[cap]

    def solve_cost(self):
        costs = sorted(set(h["cost"] for h in self.prof["ladder"]))
        for c in costs:
            if self.credit(c) == 1.0:
                return c
        return None


# ---------------------------------------------------------------- orderings

def order_tasks(tasks, mode, seed=0):
    if mode == "given":
        return list(tasks)
    if mode == "random":
        r = np.random.default_rng(seed)
        t = list(tasks)
        r.shuffle(t)
        return t
    if mode == "small_first":
        return sorted(tasks, key=lambda t: t.area)
    if mode == "large_first":
        return sorted(tasks, key=lambda t: -t.area)
    raise ValueError(mode)


# ---------------------------------------------------------------- policies

def fixed_cap(tasks, B, cap, order="given", seed=0):
    """One pass, uniform per-task cap, stop at the deadline. The reference policy."""
    spent = 0.0
    credit = 0.0
    served = 0
    for t in order_tasks(tasks, order, seed):
        c = t.cost(cap)
        if spent + c > B:
            # The deadline arrives mid-task. The task is not lost: the solver
            # keeps whatever it found before being cut off, so credit it at the
            # budget it actually got. Modelling this as a total loss would flatter
            # the adaptive policies.
            leftover = B - spent
            if leftover > 0:
                credit += t.credit(int(leftover))
                spent += leftover
                served += 1
            break
        spent += c
        credit += t.credit(cap)
        served += 1
    return dict(spent=spent, credit=credit, served=served, n=len(tasks))


def successive_widening(tasks, B, c0, eta=3.0, order="given", seed=0,
                        checkpoint=True, max_passes=12):
    """Cheap pass over everything, then progressively wider passes over the rest.

    A task drops out when its search terminates on its own or when it has already
    produced a demonstration-consistent program — both observable without labels.
    With `checkpoint=False` each pass restarts from scratch, which is the honest
    cost model for a solver that cannot resume; the resulting overhead is the
    familiar eta/(eta-1) factor of iterative deepening.
    """
    seq = order_tasks(tasks, order, seed)
    prev = {t.id: 0 for t in seq}
    alive = list(seq)
    spent = 0.0
    best_cap = {t.id: 0 for t in seq}
    cap = c0
    for _ in range(max_passes):
        if not alive or spent >= B:
            break
        nxt = []
        for t in alive:
            inc = t.cost(cap) - (prev[t.id] if checkpoint else 0)
            if inc <= 0:
                continue
            if spent + inc > B:
                alive = []
                break
            spent += inc
            prev[t.id] = t.cost(cap)
            best_cap[t.id] = max(best_cap[t.id], cap)
            if not t.terminated_by(cap) and not t.has_hit_by(cap):
                nxt.append(t)
        else:
            alive = nxt
            cap *= eta
            continue
        break
    credit = sum(t.credit(best_cap[t.id]) for t in seq if best_cap[t.id] > 0)
    served = sum(1 for t in seq if best_cap[t.id] > 0)
    return dict(spent=spent, credit=credit, served=served, n=len(seq))


def oracle(tasks, B):
    """Fund solvable tasks cheapest-first. Unrealizable; bounds the prize."""
    cand = []
    for t in tasks:
        sc = t.solve_cost()
        if sc is not None:
            cand.append((max(sc, 1), t.credit(sc)))
    cand.sort()
    spent = 0.0
    credit = 0.0
    served = 0
    for c, cr in cand:
        if spent + c > B:
            break
        spent += c
        credit += cr
        served += 1
    return dict(spent=spent, credit=credit, served=served, n=len(tasks))


# ---------------------------------------------------------------- sweep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args()

    profs = [p for p in json.load(open(a.profile)) if "error" not in p]
    tasks = [Task(p) for p in profs]
    N = len(tasks)
    total_used = sum(t.used for t in tasks)

    solve_costs = [t.solve_cost() for t in tasks]
    n_solvable = sum(1 for s in solve_costs if s is not None)
    ceiling = sum(t.credit(t.used) for t in tasks)

    print(f"{a.profile}")
    print(f"  {N} tasks; {n_solvable} fully solvable; unbounded-budget credit "
          f"{ceiling:.1f}/{N} = {100*ceiling/N:.2f}%")
    print(f"  cost of running every task to natural termination: {total_used:,} expansions")

    # Budgets spanning "far too little" to "more than enough".
    budgets = [int(total_used * f) for f in
               (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)]
    caps = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 60000]

    rows = []
    print(f"\n  {'budget':>12}  {'best fixed cap':>26}  {'widening':>18}  {'oracle':>10}")
    for B in budgets:
        best = max((fixed_cap(tasks, B, c, "given") | {"cap": c} for c in caps),
                   key=lambda r: r["credit"])
        ref = fixed_cap(tasks, B, 60000, "given")     # the deployed setting: cap == deep cap
        wid = max((successive_widening(tasks, B, c0, 3.0, "given") | {"c0": c0}
                   for c0 in (50, 100, 200, 500)), key=lambda r: r["credit"])
        orc = oracle(tasks, B)
        rows.append({"B": B, "ref": ref, "best_fixed": best, "widening": wid, "oracle": orc})
        print(f"  {B:>12,}  cap={best['cap']:>6} credit={best['credit']:>6.1f} "
              f"served={best['served']:>4}  {wid['credit']:>6.1f} (c0={wid['c0']:>4}) "
              f"  {orc['credit']:>6.1f}")

    print("\n  reference policy (single pass at the deep cap, the NVARC shape):")
    for r in rows:
        print(f"    B={r['B']:>12,}  credit={r['ref']['credit']:>6.1f}  "
              f"served={r['ref']['served']:>4}/{N}  "
              f"(best fixed cap would give {r['best_fixed']['credit']:.1f})")

    print("\n  queue order, at a budget where the tail is not reached:")
    Bmid = budgets[3]
    for cap in (500, 2000, 60000):
        line = f"    cap={cap:>6}: "
        for mode in ("given", "small_first", "large_first"):
            if mode == "random":
                continue
            r = fixed_cap(tasks, Bmid, cap, mode)
            line += f"{mode}={r['credit']:.1f}({r['served']})  "
        rr = [fixed_cap(tasks, Bmid, cap, "random", s)["credit"] for s in range(a.seeds)]
        line += f"random={np.mean(rr):.1f}+-{np.std(rr):.1f}"
        print(line)

    # The single most actionable number: how large should the per-task cap be,
    # expressed as a multiple of the average budget available per task? That
    # ratio is dimensionless, so it transfers to a system measured in seconds
    # rather than expansions. NVARC runs at roughly 1.7 (1200 s cap against a
    # 720 s average share), which is the value this is meant to test.
    print("\n  optimal cap as a multiple of the per-task budget share B/N")
    ratios = [0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.67, 2.5, 5.0, 10.0]
    print(f"    {'budget':>12} {'B/N':>8}  " + " ".join(f"r={r:<5}" for r in ratios))
    ratio_rows = []
    for B in budgets[:8]:
        share = B / N
        cr = [fixed_cap(tasks, B, max(1, int(share * r)), "given")["credit"] for r in ratios]
        best_r = ratios[int(np.argmax(cr))]
        ratio_rows.append({"B": B, "share": share, "credits": cr, "best_r": best_r})
        print(f"    {B:>12,} {share:>8.0f}  " +
              " ".join(f"{c:>6.1f}" for c in cr) + f"   -> r*={best_r}")
    rr = [x["best_r"] for x in ratio_rows]
    print(f"    r* across budgets: {rr}  (median {np.median(rr)})")
    at_167 = [x["credits"][ratios.index(1.67)] for x in ratio_rows]
    at_best = [max(x["credits"]) for x in ratio_rows]
    loss = [1 - a / b if b else 0 for a, b in zip(at_167, at_best)]
    print(f"    credit lost by running at r=1.67 instead of r*: "
          f"{['%.0f%%' % (100*x) for x in loss]}")

    print("\n  widening: checkpointed vs restart-from-scratch")
    for B in budgets[2:6]:
        on = successive_widening(tasks, B, 100, 3.0, "given", checkpoint=True)
        off = successive_widening(tasks, B, 100, 3.0, "given", checkpoint=False)
        print(f"    B={B:>12,}  checkpoint={on['credit']:>6.1f}  restart={off['credit']:>6.1f}")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"n": N, "total_used": total_used, "ceiling": ceiling,
                       "budgets": budgets, "caps": caps, "rows": rows}, f, default=float)
        print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
