"""Verify the assumption the entire allocation study rests on.

Claim: the search is deterministic and monotone in its budget, so a run capped at
c produces exactly the prefix of a run capped at C > c. If that fails, every
"replayed" frontier in this project is fiction, because they are all derived from
one deep run per task rather than from one run per budget.

Test: for a sample of tasks, run at several caps directly and check the resulting
hit ladder and the two chosen attempts against what the deep run's ladder predicts
for that cap.

    python -m experiments.test_replay --n 40
"""
from __future__ import annotations

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arcbudget.core import ghash
from arcbudget.harness import load_split, task_arrays
from arcbudget.search import Budget, search, two_attempts

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def ladder_of(res):
    return [(h.cost, h.tail, tuple(h.program),
             tuple(ghash(p).hex() if p is not None else None for p in h.preds))
            for h in res.hits]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="training")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--deep", type=int, default=60000)
    ap.add_argument("--profile", default="results/profile_training_cap60000_d3.json")
    a = ap.parse_args()

    ch, sol = load_split(DATA, a.split)
    rng = np.random.default_rng(0)
    if a.profile and os.path.exists(a.profile):
        # A task with an empty ladder passes the test trivially, so draw the
        # sample from tasks already known to produce hits. Those are the only
        # ones where a prefix mismatch could actually change a reported number.
        import json
        profs = json.load(open(a.profile))
        keys = [p["task_id"] for p in profs if p.get("ladder")]
        keys = list(rng.permutation(keys))
        print(f"sampling from {len(keys)} tasks with a non-empty ladder")
    else:
        keys = list(rng.permutation(list(ch.keys())))

    caps = [200, 1000, 5000, 20000]
    checked = 0
    with_hits = 0
    fails = []

    for k in keys:
        if checked >= a.n:
            break
        di, do, ti = task_arrays(ch[k])
        deep = search(di, do, ti, Budget(a.deep, None), max_depth=3, max_hits=12)
        dl = ladder_of(deep)
        checked += 1
        if dl:
            with_hits += 1

        for c in caps:
            if c >= a.deep:
                continue
            got = search(di, do, ti, Budget(c, None), max_depth=3, max_hits=12)
            gl = ladder_of(got)
            # what the deep run says a cap of c should have produced
            expect = [h for h in dl if h[0] <= c]

            if gl != expect:
                fails.append((k, c, "ladder", len(gl), len(expect)))
                continue
            # and the actual two attempts must agree too
            ga = two_attempts(got.hits, len(ti))
            ea = two_attempts([h for h in deep.hits if h.cost <= c], len(ti))
            if [[ghash(x).hex() for x in p] for p in ga] != \
               [[ghash(x).hex() for x in p] for p in ea]:
                fails.append((k, c, "attempts", None, None))

    print(f"checked {checked} tasks ({with_hits} with a non-empty ladder) "
          f"at caps {caps} against a deep run at {a.deep}")
    if fails:
        print(f"FAIL: {len(fails)} mismatches")
        for f in fails[:12]:
            print("   ", f)
        sys.exit(1)
    print("PASS: capped runs are exact prefixes of the deep run, "
          "so replayed budgets are exact, not approximate")


if __name__ == "__main__":
    main()
