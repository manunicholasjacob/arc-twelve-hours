"""Profile every task in a split, in parallel, and dump the cost ladders.

One deep run per task. Because the search is deterministic and monotone in its
budget, the resulting ladder replays exactly what any smaller budget would have
produced, so this single pass supports the whole allocation study.

  python experiments/run_profile.py training  --cap 40000 --seconds 12 --procs 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arcbudget.harness import load_split
from arcbudget.profile import profile_task

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_G = {}


def _init(split, cap, seconds, depth, loo_cap, loo_seconds):
    ch, sol = load_split(DATA, split)
    _G.update(ch=ch, sol=sol, cap=cap, seconds=seconds, depth=depth,
              loo_cap=loo_cap, loo_seconds=loo_seconds)


def _one(key):
    try:
        p = profile_task(
            key, _G["ch"][key], _G["cap"], _G["seconds"], _G["depth"],
            solution=_G["sol"][key] if _G["sol"] else None,
            loo_cap=_G["loo_cap"], loo_seconds=_G["loo_seconds"],
        )
        return asdict(p)
    except Exception as e:                      # never let one task kill the sweep
        return {"task_id": key, "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--cap", type=int, default=40000)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--loo-cap", type=int, default=2000)
    ap.add_argument("--loo-seconds", type=float, default=4.0)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ch, _ = load_split(DATA, a.split)
    keys = list(ch.keys())
    if a.limit:
        keys = keys[: a.limit]

    out = a.out or f"results/profile_{a.split}_cap{a.cap}_d{a.depth}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    t0 = time.time()
    args = (a.split, a.cap, a.seconds, a.depth, a.loo_cap, a.loo_seconds)
    res = []
    with Pool(a.procs, initializer=_init, initargs=args) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, keys, chunksize=4)):
            res.append(r)
            if (i + 1) % 50 == 0:
                hits = sum(1 for x in res if x.get("ladder"))
                print(f"  {i+1}/{len(keys)}  any-hit={hits}  {time.time()-t0:.0f}s", flush=True)

    with open(out, "w") as f:
        json.dump(res, f)

    errs = [r for r in res if "error" in r]
    hits = sum(1 for x in res if x.get("ladder"))
    print(f"wrote {out}: {len(res)} tasks, {hits} with >=1 demo-consistent program, "
          f"{len(errs)} errors, {time.time()-t0:.0f}s")
    for e in errs[:5]:
        print("  ERR", e["task_id"], e["error"])


if __name__ == "__main__":
    main()
