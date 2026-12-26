"""Asymmetry of the cap on the symbolic solver at the budget shares used in E1.

theory.py sweeps budgets of 1 to 50% of the full cost. E1 replays the neural trace at average shares
of 250 to 600 seconds, which are 40 to 97% of that trace's mean natural cost. This script repeats
the sweep of theory.py at those fractions, in the file order and over random queue orders, and
reports the credit kept at half and at twice the best cap. Exploratory.

    cd symbolic && python -m experiments.e1_shares ../data/profile_training_cap60000_d3.json \
        --trace ../data/reference_full_trace.json --out ../results/symbolic_e1_shares.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.deadline import Task, fixed_cap

SHARES = (250, 300, 350, 400, 450, 500, 550, 600)
THEORY = (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5)
GRID = np.geomspace(0.15, 6.0, 34)          # the grid of theory.py


def half_double(tasks, frac):
    B = int(sum(t.used for t in tasks) * frac)
    share = B / len(tasks)
    v = np.array([fixed_cap(tasks, B, max(1, int(share * r)), "given")["credit"] for r in GRID])
    i = int(v.argmax())
    at = lambda x: float(v[int(np.argmin(np.abs(GRID - x)))] / v[i])
    return at(GRID[i] / 2), at(GRID[i] * 2)


def medians(tasks, fracs):
    x = np.array([half_double(tasks, f) for f in fracs])
    return x, float(np.median(x[:, 0])), float(np.median(x[:, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--orders", type=int, default=40)
    a = ap.parse_args()

    tasks = [Task(p) for p in json.load(open(a.profile)) if "error" not in p]
    mean = float(np.mean([r["total_seconds"] for r in json.load(open(a.trace))["records"]]))
    sets = {"theory_budgets": THEORY, "e1_shares": tuple(s / mean for s in SHARES)}
    out = {"orders": a.orders, "seed": 0, "mean_natural_cost_s": mean}
    for name, fracs in sets.items():
        x, h, d = medians(tasks, fracs)
        rng = np.random.default_rng(0)
        rnd = np.array([medians([tasks[i] for i in rng.permutation(len(tasks))], fracs)[1:]
                        for _ in range(a.orders)])
        out[name] = {"fractions": list(fracs), "half": x[:, 0].tolist(), "double": x[:, 1].tolist(),
                     "half_median": h, "double_median": d,
                     "random_half_median": float(np.median(rnd[:, 0])),
                     "random_double_median": float(np.median(rnd[:, 1])),
                     "random_double_cheaper": float((rnd[:, 1] > rnd[:, 0]).mean())}
        print(f"{name}: {100*min(fracs):.0f} to {100*max(fracs):.0f}% of full cost; file order half "
              f"{h:.3f}, double {d:.3f}; {a.orders} random orders half {np.median(rnd[:, 0]):.3f}, "
              f"double {np.median(rnd[:, 1]):.3f}, doubling cheaper in {100*(rnd[:, 1] > rnd[:, 0]).mean():.0f}%")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
