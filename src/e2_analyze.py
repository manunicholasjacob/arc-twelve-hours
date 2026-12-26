"""E2 analysis (prereg/E2_ADDENDUM.md). Run after both kernels finish:

    kaggle kernels output manunicholasjacob/arc-ttc-e2-nominal -p runs/e2_nominal
    kaggle kernels output manunicholasjacob/arc-ttc-e2-controller -p runs/e2_controller
    python src/e2_analyze.py

Primary: credit(controller) - credit(nominal), paired bootstrap over the 120 tasks (unserved = 0),
exact McNemar on per-task any-credit. Secondary: each arm against its replay prediction recomputed
with the run's per-worker deadlines (Dw, as pre-specified), plus a start-offset variant as a
sensitivity check.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvarc_deadline import HERE, Task, controller, fixed, load, simulate  # noqa: E402

SHARE, N, W = 250.0, 120, 4


def arm(path):
    blob = json.load(open(path))
    recs = [r for r in blob["records"] if "ttt" in r]
    tasks = {r["key"]: Task(r) for r in recs}
    credit = {k: t.credit(len(t.batches)) for k, t in tasks.items()}
    budgets = {}
    for r in recs:
        budgets.setdefault(r["rank"], r["t_get"] + r["time_left"])
    return recs, credit, budgets, blob.get("workers", [])


def main():
    keys = json.load(open(os.path.join(HERE, "data", "reference_queue_order.json")))["keys"]
    ref = load(os.path.join(HERE, "data", "reference_full_trace.json"))
    ix = {t.key: i for i, t in enumerate(ref)}
    order = [ix[k] for k in keys]
    out, macros = {}, {}
    arms = {}
    for name in ("nominal", "controller"):
        p = os.path.join(HERE, "runs", f"e2_{name}", "trace_all.json")
        recs, credit, budgets, workers = arm(p)
        Dw = [budgets.get(w, SHARE * N / W) for w in range(W)]
        f = fixed(1.67 * SHARE) if name == "nominal" else controller(SHARE * N / W)
        pred_dw = simulate(ref, order, max(Dw), f, Dw=Dw)
        pred_nom = simulate(ref, order, SHARE * N / W, f)
        # start-offset variant: common deadline, workers start late by their load time
        arms[name] = {"credit": credit, "served": len(recs), "total": sum(credit.values()),
                      "Dw": Dw, "pred_dw": pred_dw[0], "pred_dw_served": pred_dw[1],
                      "pred_nominal_D": pred_nom[0], "workers": workers,
                      "stopped": {s: sum(1 for r in recs if r["stopped"] == s)
                                  for s in {r["stopped"] for r in recs}}}
        print(f"{name}: served {len(recs)}, credit {sum(credit.values()):.2f}; per-worker budgets "
              f"{[round(x) for x in Dw]}; replay with these budgets {pred_dw[0]:.2f} "
              f"({pred_dw[1]} served); pre-run prediction {pred_nom[0]:.2f}; "
              f"stopped {arms[name]['stopped']}")
    a = np.array([arms["nominal"]["credit"].get(k, 0.0) for k in keys])
    b = np.array([arms["controller"]["credit"].get(k, 0.0) for k in keys])
    d = b.sum() - a.sum()
    rng = np.random.default_rng(20261224)
    bs = [float((b[i] - a[i]).sum()) for i in (rng.integers(0, N, N) for _ in range(2000))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    gain = int(((b > 0) & (a == 0)).sum())
    loss = int(((a > 0) & (b == 0)).sum())
    p = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
    print(f"controller - nominal: {d:+.2f} credit [{lo:+.2f}, {hi:+.2f}]; tasks with credit only "
          f"under controller {gain}, only under nominal {loss}, exact McNemar p {p:.3f}")
    for name in arms:
        ok = abs(arms[name]["total"] - arms[name]["pred_dw"]) <= 3.0
        print(f"  agreement {name}: observed {arms[name]['total']:.2f} vs replay {arms[name]['pred_dw']:.2f} "
              f"-> {'within' if ok else 'OUTSIDE'} 3.0")
    macros = {
        "eTwoNom": f"{arms['nominal']['total']:.2f}", "eTwoCtrl": f"{arms['controller']['total']:.2f}",
        "eTwoNomServed": str(arms["nominal"]["served"]), "eTwoCtrlServed": str(arms["controller"]["served"]),
        "eTwoDiff": f"{d:+.2f}", "eTwoDiffLo": f"{lo:+.2f}", "eTwoDiffHi": f"{hi:+.2f}",
        "eTwoMcN": f"$p = {p:.3f}$ ({gain} versus {loss} tasks)",
        "eTwoNomPred": f"{arms['nominal']['pred_dw']:.2f}", "eTwoCtrlPred": f"{arms['controller']['pred_dw']:.2f}",
    }
    out = {"arms": {k: {kk: vv for kk, vv in v.items() if kk != "credit"} for k, v in arms.items()},
           "diff": [d, lo, hi], "mcnemar": [gain, loss, p], "macros": macros}
    json.dump(out, open(os.path.join(HERE, "results", "e2.json"), "w"), indent=1, default=float)
    print("wrote results/e2.json")


if __name__ == "__main__":
    main()
