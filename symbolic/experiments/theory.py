"""Why the optimal per-task cap sits where it does.

The empirical sweep says the best per-task cap is close to the per-task share of
the total budget, with a broad plateau below it and a sharp fall above. This file
derives that shape and checks the derivation against the measured profile, so the
claim rests on a mechanism rather than on one curve.

Setup. N tasks share a total budget B under a hard deadline. Task i would consume
X_i if run to natural termination, and becomes correct at cost S_i (infinite if
never). A uniform policy picks one cap c, works through the queue, and stops when
B runs out. Task i then costs min(c, X_i).

Number of tasks served:      n(c) = min(N, B / E[min(c, X)])
Fraction solved once served: p(c) = P(S <= c)
Expected score:              V(c) = n(c) * p(c)

Two regimes.

  c small enough that E[min(c, X)] <= B/N. Every task is served, n = N, and
  V(c) = N * p(c). Increasing c is free score: the plateau.

  c beyond that. n(c) = B / E[min(c, X)] and falls roughly as 1/c whenever most
  tasks exhaust their cap, because then E[min(c, X)] ~ c. Meanwhile p(c) has
  already flattened, since the solve-cost distribution is heavily right-skewed and
  its mass sits far below c. So V ~ B*p_inf/c: a hyperbola.

The critical cap is therefore the c solving E[min(c, X)] = B/N. When the cost
distribution is dominated by tasks that never terminate on their own — which is
exactly the ARC situation, where most tasks are unsolvable and the searcher runs
until it is stopped — E[min(c, X)] ~ c and the critical cap collapses to

    c* ~ B/N,     i.e.  r* = c*/(B/N) ~ 1.

The asymmetry is the practical point. Below r* the cost of being wrong is the
small slope of p; above r* it is a factor of r in tasks served. Being half as
generous as optimal is nearly free. Being twice as generous halves the score.
Anyone setting a per-task cap under a deadline should therefore undershoot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.deadline import Task, fixed_cap


def predicted_r_star(tasks, B):
    """Solve E[min(c, X)] = B/N for c, then express it as a ratio."""
    N = len(tasks)
    share = B / N
    X = np.array([t.used for t in tasks], dtype=float)
    lo, hi = 1.0, X.max() * 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.minimum(mid, X).mean() < share:
            lo = mid
        else:
            hi = mid
    return lo / share, lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    profs = [p for p in json.load(open(a.profile)) if "error" not in p]
    tasks = [Task(p) for p in profs]
    N = len(tasks)
    X = np.array([t.used for t in tasks], dtype=float)
    total = X.sum()

    frac_exhaust = float((X >= 0.999 * X.max()).mean())
    print(f"{a.profile}")
    print(f"  {N} tasks; {100*frac_exhaust:.1f}% run to the deep cap without terminating")
    print(f"  E[X] = {X.mean():,.0f}, median {np.median(X):,.0f}")

    print(f"\n  {'budget':>12} {'B/N':>9} {'r* predicted':>13} {'r* measured':>12} "
          f"{'V(r*)':>8} {'V(1.67)':>8}")
    rows = []
    for f in (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5):
        B = int(total * f)
        share = B / N
        r_pred, c_pred = predicted_r_star(tasks, B)
        grid = np.geomspace(0.15, 6.0, 34)
        vals = [fixed_cap(tasks, B, max(1, int(share * r)), "given")["credit"] for r in grid]
        r_meas = float(grid[int(np.argmax(vals))])
        v_best = max(vals)
        v167 = fixed_cap(tasks, B, max(1, int(share * 1.67)), "given")["credit"]
        rows.append({"B": B, "share": share, "r_pred": r_pred,
                     "r_meas": r_meas, "v_best": v_best, "v_167": v167,
                     "grid": grid.tolist(), "vals": vals})
        print(f"  {B:>12,} {share:>9,.0f} {r_pred:>13.2f} {r_meas:>12.2f} "
              f"{v_best:>8.1f} {v167:>8.1f}")

    rp = np.array([r["r_pred"] for r in rows])
    rm = np.array([r["r_meas"] for r in rows])
    print(f"\n  predicted vs measured r*: mean abs error {np.abs(rp-rm).mean():.2f} "
          f"(predicted {rp.mean():.2f}, measured {rm.mean():.2f})")

    # asymmetry: how much score survives at r*/2 versus 2*r*
    print(f"\n  asymmetry of the loss around r*")
    print(f"    {'budget':>12}  {'V(r*/2)/V(r*)':>14}  {'V(2r*)/V(r*)':>13}")
    for r in rows:
        grid = np.array(r["grid"])
        vals = np.array(r["vals"])
        rs = r["r_meas"]

        def at(x):
            return float(vals[int(np.argmin(np.abs(grid - x)))])
        v = at(rs)
        if v <= 0:
            continue
        print(f"    {r['B']:>12,}  {at(rs/2)/v:>14.2f}  {at(rs*2)/v:>13.2f}")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"n": N, "total": float(total),
                       "frac_exhaust": frac_exhaust, "rows": rows}, f, default=float)
        print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
