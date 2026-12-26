"""Allocation analysis over a profile file.

The question this answers: given a fixed *total* test-time compute budget shared
across a set of tasks, how much does it matter how that budget is divided?

Three frontiers are computed.

  uniform  every task gets the same cap. This is what every published ARC system
           does, and it is the baseline to beat.
  oracle   the answer is known in advance; fund exactly the tasks that can be
           solved, cheapest first. Not achievable, but it bounds the prize.
  screened a two-phase policy: give every task a small screening budget, keep
           only the tasks whose *label-free* signals look promising, and spend
           the rest of the budget on those. This is achievable at test time.

An important detail in the cost model: a task does not always consume its cap.
The search self-terminates when it runs out of reachable states or collects
enough programs, and a worker that finishes early moves on. So the cost of a cap
c is sum_i min(c, used_i), not N*c. Ignoring that would overstate the saving from
any adaptive scheme.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arcbudget.profile import score_at_budget, first_solve_cost


# ---------------------------------------------------------------- task model

class Task:
    """Everything the allocator may know, separated from what it may not."""

    def __init__(self, p):
        self.id = p["task_id"]
        self.n_test = p["n_test"]
        self.used = p["used"]                     # what an unbounded run consumed
        self.solve_cost = first_solve_cost(p)     # None if never solved. ORACLE ONLY.
        self.prof = p
        # --- label-free signals -------------------------------------------
        self.loo = p.get("loo_score")
        self.loo_cost = p.get("loo_cost", 0)
        self.progress = p.get("progress") or []
        self.feat = p.get("feat", {})
        self.hit_costs = sorted(h["cost"] for h in p["ladder"])

    def cost(self, cap):
        return min(cap, self.used)

    def solved(self, cap):
        if self.solve_cost is None:
            return False
        return self.solve_cost <= cap

    def partial_at(self, cap):
        """Best demo agreement reached by budget `cap`. Label-free."""
        best = 0.0
        for c, p, _ in self.progress:
            if c <= cap:
                best = max(best, p)
        return best

    def shape_match_at(self, cap):
        best = 0
        for c, _, sm in self.progress:
            if c <= cap:
                best = max(best, sm)
        return best

    def hits_by(self, cap):
        return sum(1 for c in self.hit_costs if c <= cap)


# ---------------------------------------------------------------- frontiers

def uniform_frontier(tasks, caps):
    out = []
    for c in caps:
        cost = sum(t.cost(c) for t in tasks)
        solved = sum(1 for t in tasks if t.solved(c))
        out.append((c, cost, solved))
    return out


def oracle_frontier(tasks, budgets):
    """Cheapest-first knapsack over the tasks that are solvable at all."""
    solvable = sorted((t for t in tasks if t.solve_cost is not None),
                      key=lambda t: t.solve_cost)
    cum = np.cumsum([t.solve_cost for t in solvable]) if solvable else np.array([])
    out = []
    for B in budgets:
        n = int(np.searchsorted(cum, B, side="right")) if len(cum) else 0
        out.append((B, float(cum[n - 1]) if n else 0.0, n))
    return out


def screened_frontier(tasks, screen_caps, big_caps, rule):
    """Two-phase: screen everyone at s, promote by `rule`, fund promoted at C."""
    out = []
    for s in screen_caps:
        keep = [t for t in tasks if rule(t, s)]
        base = sum(t.cost(s) for t in tasks)
        for C in big_caps:
            if C <= s:
                continue
            extra = sum(t.cost(C) - t.cost(s) for t in keep)
            solved = sum(1 for t in keep if t.solved(C))
            # tasks cut at screening still keep whatever they found by then
            solved += sum(1 for t in tasks if t not in keep and t.solved(s))
            out.append((s, C, base + extra, solved))
    return out


# ---------------------------------------------------------------- rules

def rule_any_hit(t, s):
    return t.hits_by(s) > 0


def rule_partial(thresh):
    def f(t, s):
        return t.partial_at(s) >= thresh
    return f


def rule_partial_or_hit(thresh):
    def f(t, s):
        return t.hits_by(s) > 0 or t.partial_at(s) >= thresh
    return f


def rule_shape(t, s):
    return t.shape_match_at(s) >= max(1, t.feat.get("n_demo", 1))


def rule_all(t, s):
    return True


# ---------------------------------------------------------------- reporting

def pareto(points):
    """Keep only (cost, solved) points not dominated by a cheaper, better one."""
    pts = sorted(points)
    best = -1
    out = []
    for cost, solved in pts:
        if solved > best:
            out.append((cost, solved))
            best = solved
    return out


def signal_quality(tasks, s):
    """How well does each label-free signal at budget s predict eventual solvability?"""
    y = np.array([t.solve_cost is not None for t in tasks])
    if y.sum() == 0:
        return None
    rows = {}
    sigs = {
        "any_hit_by_s": np.array([t.hits_by(s) > 0 for t in tasks], dtype=float),
        "partial_at_s": np.array([t.partial_at(s) for t in tasks]),
        "shape_match_at_s": np.array([t.shape_match_at(s) for t in tasks], dtype=float),
        "loo_score": np.array([t.loo if t.loo is not None else 0.0 for t in tasks]),
        "same_shape_all": np.array([float(t.feat.get("same_shape_all", 0)) for t in tasks]),
        "mean_in_area": np.array([t.feat.get("mean_in_area", 0.0) for t in tasks]),
        "n_demo": np.array([float(t.feat.get("n_demo", 0)) for t in tasks]),
    }
    for name, x in sigs.items():
        if x.std() == 0:
            rows[name] = {"auc": None, "note": "constant"}
            continue
        rows[name] = {"auc": round(float(auc(x, y)), 4),
                      "mean_solvable": round(float(x[y].mean()), 4),
                      "mean_unsolvable": round(float(x[~y].mean()), 4)}
    return rows


def auc(scores, labels):
    """Rank-based AUC, ties handled by average rank."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    s = scores[order]
    r = np.arange(1, len(scores) + 1, dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = r[i:j + 1].mean()
        i = j + 1
    pos = ranks[labels]
    n1, n0 = labels.sum(), (~labels).sum()
    return (pos.sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    profs = [p for p in json.load(open(a.profile)) if "error" not in p]
    tasks = [Task(p) for p in profs]
    N = len(tasks)
    solvable = [t for t in tasks if t.solve_cost is not None]

    print(f"{a.profile}")
    print(f"  {N} tasks, {len(solvable)} solvable at any budget "
          f"({100*len(solvable)/N:.1f}%)")
    if not solvable:
        print("  nothing solvable -> no allocation question to ask here.")
        return
    sc = np.array([t.solve_cost for t in solvable])
    print(f"  solve cost: min {sc.min()} median {int(np.median(sc))} "
          f"p90 {int(np.percentile(sc,90))} max {sc.max()}")
    used = np.array([t.used for t in tasks])
    print(f"  budget consumed at the deep cap: median {int(np.median(used))} "
          f"total {used.sum()}")
    unsolv = np.array([t.used for t in tasks if t.solve_cost is None])
    print(f"  share of total compute spent on never-solvable tasks: "
          f"{100*unsolv.sum()/used.sum():.1f}%")

    caps = sorted(set(int(x) for x in np.unique(np.concatenate([
        np.geomspace(50, max(used.max(), 100), 60), sc.astype(float)]))))

    uni = uniform_frontier(tasks, caps)
    uni_pts = pareto([(c, s) for _, c, s in uni])
    budgets = [c for _, c, _ in uni]
    ora = oracle_frontier(tasks, budgets)
    ora_pts = pareto([(c, s) for _, c, s in ora])

    print("\n  uniform frontier (total expansions -> tasks solved)")
    for c, s in uni_pts[-8:]:
        print(f"    {int(c):>10,}  {s}")

    print("\n  signal quality at a small screening budget")
    for s in (500, 2000, 5000):
        q = signal_quality(tasks, s)
        if q is None:
            continue
        print(f"    screen at {s} expansions:")
        for k, v in sorted(q.items(), key=lambda kv: -(kv[1].get("auc") or 0)):
            if v.get("auc") is None:
                continue
            print(f"      {k:<20} AUC={v['auc']:.3f}  "
                  f"solvable {v['mean_solvable']}  unsolvable {v['mean_unsolvable']}")

    rules = {
        "all (uniform)": rule_all,
        "any_hit_by_s": rule_any_hit,
        "partial>=0.5": rule_partial(0.5),
        "partial>=0.8": rule_partial(0.8),
        "hit or partial>=0.8": rule_partial_or_hit(0.8),
        "all_shapes_match": rule_shape,
    }
    screen_caps = [200, 500, 1000, 2000, 5000]
    big_caps = caps
    print("\n  best screened frontier per rule (interpolated at matched budget)")
    ref_budget = float(np.median(budgets))
    results = {}
    for name, rule in rules.items():
        pts = pareto([(c, s) for _, _, c, s in
                      screened_frontier(tasks, screen_caps, big_caps, rule)])
        results[name] = pts
        print(f"    {name:<22} " + "  ".join(
            f"{int(c/1000)}k:{s}" for c, s in pts[-5:]))

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({
                "n_tasks": N,
                "n_solvable": len(solvable),
                "solve_costs": sc.tolist(),
                "used": used.tolist(),
                "uniform": uni_pts,
                "oracle": ora_pts,
                "screened": {k: v for k, v in results.items()},
                "signals": {str(s): signal_quality(tasks, s) for s in (500, 2000, 5000)},
            }, f)
        print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
