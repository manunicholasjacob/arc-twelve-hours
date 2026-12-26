"""Robustness checks on the allocation result.

Three ways the headline could be an artifact rather than a finding:

  split-half   r* and the widening advantage were read off one set of 1000 tasks.
               If they differ between two random halves, they are noise.
  eta          successive widening has one free parameter. If the advantage only
               appears at eta = 3, it is a tuned result, not a structural one.
  ordering     the queue order in the main sweep was the arbitrary JSON order.
               If the advantage depends on that order, it is luck.

Also included: a bootstrap on the headline "credit at r=1.67 versus at r*", since
that is the number most likely to be quoted.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.deadline import Task, fixed_cap, successive_widening, oracle


def best_over_ratios(tasks, B, ratios):
    share = B / len(tasks)
    vals = [fixed_cap(tasks, B, max(1, int(share * r)), "given")["credit"] for r in ratios]
    i = int(np.argmax(vals))
    return ratios[i], vals[i], vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()

    profs = [p for p in json.load(open(a.profile)) if "error" not in p]
    tasks = [Task(p) for p in profs]
    N = len(tasks)
    total = sum(t.used for t in tasks)
    ratios = [0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.67, 2.5, 5.0]
    rng = np.random.default_rng(0)

    print(f"{a.profile}: {N} tasks\n")

    # ---------------------------------------------------------------- split half
    print("split-half: r* and the r=1.67 penalty on two disjoint halves")
    idx = rng.permutation(N)
    halves = [[tasks[i] for i in idx[:N // 2]], [tasks[i] for i in idx[N // 2:]]]
    print(f"  {'budget frac':>12}  " + "  ".join(f"half{h}: r* / penalty" for h in (1, 2)))
    for f in (0.02, 0.05, 0.1, 0.2, 0.35):
        line = f"  {f:>12.2f}  "
        for h in halves:
            B = int(sum(t.used for t in h) * f)
            r, v, vals = best_over_ratios(h, B, ratios)
            v167 = vals[ratios.index(1.67)]
            pen = 1 - v167 / v if v else 0
            line += f"r*={r:<5} pen={100*pen:>3.0f}%   "
        print(line)

    # ---------------------------------------------------------------- eta
    print("\neta sensitivity of successive widening (credit; best fixed cap in brackets)")
    print(f"  {'budget':>12}  " + "  ".join(f"eta={e}" for e in (1.5, 2.0, 3.0, 5.0, 8.0))
          + "   [best fixed]")
    for f in (0.02, 0.05, 0.1, 0.2):
        B = int(total * f)
        row = []
        for eta in (1.5, 2.0, 3.0, 5.0, 8.0):
            best = max(successive_widening(tasks, B, c0, eta, "given")["credit"]
                       for c0 in (50, 100, 200, 500))
            row.append(best)
        _, vfix, _ = best_over_ratios(tasks, B, ratios)
        print(f"  {B:>12,}  " + "  ".join(f"{v:>6.1f}" for v in row) + f"   [{vfix:>6.1f}]")

    # ---------------------------------------------------------------- ordering
    print("\nordering sensitivity of the widening advantage")
    print(f"  {'budget':>12}  {'given':>8} {'small_first':>12} {'large_first':>12} "
          f"{'random mean+-sd':>18}")
    for f in (0.02, 0.05, 0.1, 0.2):
        B = int(total * f)
        vals = {}
        for mode in ("given", "small_first", "large_first"):
            vals[mode] = max(successive_widening(tasks, B, c0, 3.0, mode)["credit"]
                             for c0 in (50, 100, 200, 500))
        rnd = [max(successive_widening(tasks, B, c0, 3.0, "random", s)["credit"]
                   for c0 in (50, 100, 200, 500)) for s in range(6)]
        print(f"  {B:>12,}  {vals['given']:>8.1f} {vals['small_first']:>12.1f} "
              f"{vals['large_first']:>12.1f} "
              f"{np.mean(rnd):>10.1f}+-{np.std(rnd):<5.1f}")

    # ---------------------------------------------------------------- bootstrap
    print(f"\nbootstrap over tasks ({a.boot} resamples), budget = 10% of full cost")
    B_frac = 0.10
    pens, wid_gains = [], []
    for _ in range(a.boot):
        samp = [tasks[i] for i in rng.integers(0, N, N)]
        B = int(sum(t.used for t in samp) * B_frac)
        r, v, vals = best_over_ratios(samp, B, ratios)
        if v <= 0:
            continue
        pens.append(1 - vals[ratios.index(1.67)] / v)
        w = max(successive_widening(samp, B, c0, 3.0, "given")["credit"]
                for c0 in (50, 100, 200))
        wid_gains.append(w / v - 1)
    pens = np.array(pens)
    wid_gains = np.array(wid_gains)
    print(f"  credit lost at r=1.67 vs r*: median {100*np.median(pens):.1f}%  "
          f"95% CI [{100*np.percentile(pens,2.5):.1f}%, {100*np.percentile(pens,97.5):.1f}%]")
    print(f"  widening gain over best fixed cap: median {100*np.median(wid_gains):+.1f}%  "
          f"95% CI [{100*np.percentile(wid_gains,2.5):+.1f}%, "
          f"{100*np.percentile(wid_gains,97.5):+.1f}%]")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"penalty_167": pens.tolist(),
                       "widening_gain": wid_gains.tolist()}, f)
        print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
