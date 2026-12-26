"""E1: replay the instrumented NVARC trace under a hard deadline (PREREGISTRATION_3.md).

The solver checks the per-task cap before each decode batch and never interrupts test-time
training, so a task under cap c runs TTT and then every batch whose start offset is <= c. The
trace logs TTT seconds and per-batch seconds, so the cost and the candidates of any capped run
can be rebuilt exactly. Four workers share one FIFO queue; the global deadline cuts the tail.

    python src/nvarc_deadline.py                      # point estimates + bootstrap, writes results/
    python src/nvarc_deadline.py --boot 200 --quick   # fast smoke
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = 4                       # workers (L4x4)
SHARES = [250, 300, 350, 400, 450, 500, 550, 600]
R_GRID = np.geomspace(0.25, 4.0, 25)
R_NOMINAL = 1.67
ALPHA = 0.8
CAP_MIN, CAP_MAX = 120.0, 1800.0
OBSERVED_CAP = 1200.0


# ---------------------------------------------------------------- task model

class Task:
    """One traced task: batch timing and, per batch, the candidates it produced."""

    def __init__(self, rec):
        self.key = rec["key"]
        self.n_test = rec.get("n_test") or 1
        self.ttt = float(rec["ttt"]["seconds"])
        self.over = max(0.0, float(rec["total_seconds"]) - self.ttt - float(rec["decode_seconds"]))
        self.batches = rec["batches"]
        secs = [float(b.get("seconds", 0.0)) for b in self.batches]
        self.start = []                      # offset of each batch start from task start
        t = self.over + self.ttt
        for s in secs:
            self.start.append(t)
            t += s
        self.end = [a + s for a, s in zip(self.start, secs)]
        self.natural = t                     # cost with no cap (as observed)
        self.censored = rec.get("stopped") == "task_timeout"
        self._credit_cache = {}

    def n_run(self, cap):
        """Number of batches that start at or before the cap."""
        k = 0
        for s in self.start:
            if s <= cap:
                k += 1
            else:
                break
        return k

    def cost(self, cap):
        k = self.n_run(cap)
        return self.end[k - 1] if k else self.over + self.ttt

    def credit(self, k):
        """kgmon credit using the first k flat batches (exactly the batches that ran)."""
        if k in self._credit_cache:
            return self._credit_cache[k]
        by_test = defaultdict(lambda: defaultdict(list))
        for b in self.batches[:k]:
            for c in b["cands"]:
                by_test[c["test_idx"]][c["hash"]].append(c)
        ok = 0
        for groups in by_test.values():
            scored = sorted(((len(cs) - float(np.mean([np.mean(c["aug"]) for c in cs])),
                              any(c.get("correct") for c in cs)) for cs in groups.values()),
                            key=lambda x: -x[0])
            if any(cor for _, cor in scored[:2]):
                ok += 1
        v = ok / self.n_test
        self._credit_cache[k] = v
        return v


def load(path):
    blob = json.load(open(path))
    return [Task(r) for r in blob["records"] if "ttt" in r]


# ---------------------------------------------------------------- simulator

def simulate(tasks, order, D, cap_fn, optimistic=False, Dw=None):
    """Run the queue. cap_fn(time_now, tasks_left_including_this) -> cap in seconds.

    Returns credit, tasks served, per-task credit vector (by position in `order`).
    Dw, if given, is a per-worker deadline list (used to compare with a real run whose
    workers started at slightly different times after the staggered model load).
    """
    free = [(0.0, w) for w in range(W)]
    heapq.heapify(free)
    n = len(order)
    per = np.zeros(n)
    served = 0
    for pos, idx in enumerate(order):
        t0, w = heapq.heappop(free)
        Dk = Dw[w] if Dw is not None else D
        if t0 >= Dk:
            heapq.heappush(free, (t0, w))
            continue
        tk = tasks[idx]
        cap = cap_fn(t0, n - pos) if Dw is None else cap_fn(t0, n - pos, Dk)
        k = tk.n_run(cap)
        # global deadline: keep batches that end (or start, if optimistic) before D
        while k > 0:
            edge = tk.start[k - 1] if optimistic else tk.end[k - 1]
            if t0 + edge <= Dk:
                break
            k -= 1
        served += 1
        per[pos] = tk.credit(k)
        used = tk.end[k - 1] if k else tk.over + tk.ttt
        # a task whose next batch was refused by the deadline still holds the worker to D
        if k < tk.n_run(cap):
            used = max(used, Dk - t0)
        heapq.heappush(free, (t0 + used, w))
    return float(per.sum()), served, per


def fixed(c):
    return lambda now, left, Dk=None: c


def controller(D, alpha=ALPHA):
    def f(now, left, Dk=None):
        cap = alpha * max(0.0, (Dk if Dk is not None else D) - now) * W / max(1, left)
        return float(min(CAP_MAX, max(CAP_MIN, cap)))
    return f


_PAD = {}


def _padded(tasks):
    """Batch starts and ends as padded arrays, for a vectorised mean cost."""
    key = id(tasks)
    if key not in _PAD:
        m = max(len(t.start) for t in tasks)
        S = np.full((len(tasks), m), np.inf)
        E = np.zeros((len(tasks), m + 1))
        for i, t in enumerate(tasks):
            S[i, :len(t.start)] = t.start
            E[i, 0] = t.over + t.ttt
            E[i, 1:len(t.end) + 1] = t.end
        _PAD[key] = (S, E)
    return _PAD[key]


def predicted_cap(tasks, idx, share):
    """Solve mean_i cost_i(c) = share for c by bisection; None if infeasible."""
    S, E = _padded(tasks)
    S, E = S[idx], E[idx]
    rows = np.arange(len(idx))

    def mean_cost(c):
        k = (S <= c).sum(axis=1)
        return float(E[rows, k].mean())
    if mean_cost(0.0) > share:
        return None
    lo, hi = 0.0, 4000.0
    if mean_cost(hi) <= share:
        return hi
    for _ in range(40):
        mid = (lo + hi) / 2
        if mean_cost(mid) <= share:
            lo = mid
        else:
            hi = mid
    return lo


def evaluate(tasks, order, share, optimistic=False):
    """All policies at one budget for one queue (order = list of task indices)."""
    N = len(order)
    D = share * N / W
    grid = {}
    for r in R_GRID:
        grid[float(r)] = simulate(tasks, order, D, fixed(r * share), optimistic)
    nominal = simulate(tasks, order, D, fixed(R_NOMINAL * share), optimistic)
    cstar = predicted_cap(tasks, order, share)
    pred = simulate(tasks, order, D, fixed(cstar), optimistic) if cstar is not None else None
    ctrl = simulate(tasks, order, D, controller(D), optimistic)
    obs1200 = simulate(tasks, order, D, fixed(OBSERVED_CAP), optimistic)
    vals = {r: v[0] for r, v in grid.items()}
    r_best = max(vals, key=lambda r: (vals[r], -r))
    return {"share": share, "D": D, "grid": vals,
            "served": {r: v[1] for r, v in grid.items()},
            "r_best": r_best, "v_best": vals[r_best],
            "r_pred": (cstar / share) if cstar is not None else None,
            "v_pred": pred[0] if pred else None, "per_pred": pred[2] if pred else None,
            "v_nominal": nominal[0], "served_nominal": nominal[1], "per_nominal": nominal[2],
            "v_ctrl": ctrl[0], "served_ctrl": ctrl[1], "per_ctrl": ctrl[2],
            "v_1200": obs1200[0], "served_1200": obs1200[1],
            "per_best": grid[r_best][2]}


def at(vals, x):
    rs = np.array(sorted(vals))
    return vals[float(rs[int(np.argmin(np.abs(np.log(rs) - np.log(x))))])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=os.path.join(HERE, "data", "reference_full_trace.json"))
    ap.add_argument("--order", default=os.path.join(HERE, "data", "reference_queue_order.json"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "e1_deadline_replay.json"))
    a = ap.parse_args()

    tasks = load(a.trace)
    key_ix = {t.key: i for i, t in enumerate(tasks)}
    logged = [key_ix[k] for k in json.load(open(a.order))["keys"] if k in key_ix]
    assert len(logged) == len(tasks) == 120, (len(logged), len(tasks))
    N = len(tasks)
    full = sum(t.credit(len(t.batches)) for t in tasks)
    print(f"{N} tasks; uncapped credit {full:.2f} = {100*full/N:.2f}%; "
          f"mean natural cost {np.mean([t.natural for t in tasks]):.1f} s; "
          f"mean TTT floor {np.mean([t.ttt + t.over for t in tasks]):.1f} s; "
          f"{sum(t.censored for t in tasks)} censored at 1200 s")

    out = {"n": N, "uncapped_credit": full, "points": [], "boot": {}}
    print(f"\n{'s':>5} {'D h':>6} {'r_pred':>7} {'V(pred)':>8} {'r_best':>7} {'V_best':>7} "
          f"{'V(1.67)':>8} {'V_ctrl':>7} {'V(1200s)':>8} {'served p/n/c':>14}  opt:V_best")
    for s in SHARES:
        e = evaluate(tasks, logged, s)
        eo = evaluate(tasks, logged, s, optimistic=True)
        rp = f"{e['r_pred']:.2f}" if e["r_pred"] else "infeas"
        vp = f"{e['v_pred']:.2f}" if e["v_pred"] is not None else "-"
        sp = "-"
        if e["r_pred"]:
            sp = simulate(tasks, logged, e["D"], fixed(e["r_pred"] * s))[1]
        print(f"{s:>5} {e['D']/3600:>6.2f} {rp:>7} {vp:>8} {e['r_best']:>7.2f} {e['v_best']:>7.2f} "
              f"{e['v_nominal']:>8.2f} {e['v_ctrl']:>7.2f} {e['v_1200']:>8.2f} "
              f"{str(sp)+'/'+str(e['served_nominal'])+'/'+str(e['served_ctrl']):>14}  {eo['v_best']:.2f}")
        keep = {k: v for k, v in e.items() if not k.startswith("per_")}
        keep["grid"] = {str(k): v for k, v in e["grid"].items()}
        keep["served"] = {str(k): v for k, v in e["served"].items()}
        keep["optimistic"] = {"v_best": eo["v_best"], "v_pred": eo["v_pred"],
                              "v_nominal": eo["v_nominal"], "v_ctrl": eo["v_ctrl"]}
        out["points"].append(keep)

    # ---- hypotheses on point estimates
    print("\nH1 V(r_pred) >= 0.95 V_best; H4 V_ctrl >= 0.95 V_best; asymmetry around r_best")
    asym_lo, asym_hi = [], []
    for p in out["points"]:
        vals = {float(k): v for k, v in p["grid"].items()}
        vb = p["v_best"]
        h1 = (p["v_pred"] is not None) and p["v_pred"] >= 0.95 * vb
        h4 = p["v_ctrl"] >= 0.95 * vb
        lo = at(vals, p["r_best"] / 2) / vb if vb else float("nan")
        hi = at(vals, p["r_best"] * 2) / vb if vb else float("nan")
        asym_lo.append(lo)
        asym_hi.append(hi)
        print(f"  s={p['share']:>4}: H1 {'pass' if h1 else 'FAIL'} "
              f"({(p['v_pred'] or 0)/vb:.3f})  H4 {'pass' if h4 else 'FAIL'} ({p['v_ctrl']/vb:.3f})  "
              f"V(r*/2)/V(r*) {lo:.3f}  V(2r*)/V(r*) {hi:.3f}")
    print(f"  H2 median V(r*/2)/V(r*) {np.median(asym_lo):.3f} vs median V(2r*)/V(r*) "
          f"{np.median(asym_hi):.3f} -> {'pass' if np.median(asym_lo) > np.median(asym_hi) else 'FAIL'}")
    out["h2"] = {"median_half": float(np.median(asym_lo)), "median_double": float(np.median(asym_hi))}

    # ---- paired bootstrap: resample tasks, random queue order each time
    if a.boot:
        rng = np.random.default_rng(a.seed)
        print(f"\npaired bootstrap, {a.boot} resamples (tasks with replacement, random order)")
        res = {s: {"pred_minus_nom": [], "ctrl_minus_nom": [], "ctrl_over_best": [],
                   "pred_over_best": [], "best_minus_nom": []} for s in SHARES}
        for b in range(a.boot):
            idx = rng.integers(0, N, N).tolist()
            rng.shuffle(idx)
            for s in SHARES:
                D = s * N / W
                vals = [simulate(tasks, idx, D, fixed(r * s))[0] for r in R_GRID]
                vb = max(vals)
                vn = simulate(tasks, idx, D, fixed(R_NOMINAL * s))[0]
                vc = simulate(tasks, idx, D, controller(D))[0]
                cs = predicted_cap(tasks, idx, s)
                vp = simulate(tasks, idx, D, fixed(cs))[0] if cs is not None else float("nan")
                r = res[s]
                r["pred_minus_nom"].append(vp - vn)
                r["ctrl_minus_nom"].append(vc - vn)
                r["best_minus_nom"].append(vb - vn)
                r["ctrl_over_best"].append(vc / vb if vb else float("nan"))
                r["pred_over_best"].append(vp / vb if vb else float("nan"))
            if (b + 1) % 200 == 0:
                print(f"  {b+1}/{a.boot}", flush=True)
        print(f"\n{'s':>5} {'pred-nom [95% CI]':>26} {'ctrl-nom [95% CI]':>26} "
              f"{'ctrl/best [95% CI]':>24} {'pred/best [95% CI]':>24}")
        for s in SHARES:
            r = res[s]
            row = {}
            for k, v in r.items():
                v = np.array(v, dtype=float)
                v = v[~np.isnan(v)]
                row[k] = [float(np.median(v)), float(np.percentile(v, 2.5)),
                          float(np.percentile(v, 97.5)), int(len(v))]
            out["boot"][str(s)] = row
            f = lambda k, d=2: f"{row[k][0]:+.{d}f} [{row[k][1]:+.{d}f}, {row[k][2]:+.{d}f}]"
            g = lambda k: f"{row[k][0]:.3f} [{row[k][1]:.3f}, {row[k][2]:.3f}]"
            print(f"{s:>5} {f('pred_minus_nom'):>26} {f('ctrl_minus_nom'):>26} "
                  f"{g('ctrl_over_best'):>24} {g('pred_over_best'):>24}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
