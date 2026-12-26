"""EXPLORATORY (not pre-registered): why the critical-cap rule fails at tight budgets.

The pre-registered rule sets the cap where every task is just served, E[cost(c)] = B/N. The
general model it came from is V(c) = n(c) p(c), n(c) = N min(1, (B/N) / E[cost(c)]), with p(c) the
mean credit of a served task under cap c. On the symbolic solver p(c) is flat at the critical
cap, so serving everyone is right. Test-time training front-loads a fixed cost, so p(c) is still
rising there and the general model can prefer serving fewer tasks fully. This script maximises
the general model directly, from per-task marginals only (no queue simulation), and compares the
cap it picks with the replay's best fixed cap.

    python src/e1_fluid_exploratory.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvarc_deadline import (HERE, R_GRID, SHARES, W, fixed, load, predicted_cap,  # noqa: E402
                            simulate)


def main():
    tasks = load(os.path.join(HERE, "data", "reference_full_trace.json"))
    keys = json.load(open(os.path.join(HERE, "data", "reference_queue_order.json")))["keys"]
    ix = {t.key: i for i, t in enumerate(tasks)}
    order = [ix[k] for k in keys]
    N = len(tasks)
    floor = np.mean([t.ttt + t.over for t in tasks])
    print(f"mean fixed cost before the first decode batch: {floor:.1f} s")
    print(f"\n{'s':>5} {'r crit':>7} {'r fluid':>8} {'r replay':>9} {'V crit':>7} {'V fluid':>8} "
          f"{'V replay':>9}  {'p(crit)':>8} {'p(fluid)':>9}")
    rows = []
    for s in SHARES:
        D = s * N / W
        caps = R_GRID * s
        m = np.array([np.mean([t.cost(c) for t in tasks]) for c in caps])
        p = np.array([np.mean([t.credit(t.n_run(c)) for t in tasks]) for c in caps])
        vfl = N * p * np.minimum(1.0, s / m)
        jf = int(np.argmax(vfl))
        sim = np.array([simulate(tasks, order, D, fixed(c))[0] for c in caps])
        js = int(np.argmax(sim))
        cc = predicted_cap(tasks, list(range(N)), s)
        rc = cc / s if cc else float("nan")
        vc = simulate(tasks, order, D, fixed(cc))[0] if cc else float("nan")
        pc = np.mean([t.credit(t.n_run(cc)) for t in tasks]) if cc else float("nan")
        print(f"{s:>5} {rc:>7.2f} {R_GRID[jf]:>8.2f} {R_GRID[js]:>9.2f} {vc:>7.2f} "
              f"{sim[jf]:>8.2f} {sim[js]:>9.2f}  {pc:>8.3f} {p[jf]:>9.3f}")
        rows.append({"share": s, "r_crit": rc, "r_fluid": float(R_GRID[jf]),
                     "r_replay": float(R_GRID[js]), "v_crit": vc, "v_fluid_in_replay": float(sim[jf]),
                     "v_replay_best": float(sim[js])})
    json.dump(rows, open(os.path.join(HERE, "results", "e1_fluid_exploratory.json"), "w"), indent=1)
    print("\nwrote results/e1_fluid_exploratory.json")


if __name__ == "__main__":
    main()
