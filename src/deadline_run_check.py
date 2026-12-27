"""Exploratory: compare the replay with an earlier real run that stopped at its deadline.

The run (August 2026, Kaggle L4x4, four hours, same configuration, 1200 s cap) served 87 of 120 tasks.
The two full traces are replayed with that run's queue order and each worker's own deadline.

    python src/deadline_run_check.py
"""
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvarc_deadline import HERE, OBSERVED_CAP, W, fixed, load, simulate  # noqa: E402

D = lambda f: os.path.join(HERE, "data", f)
blob = json.load(open(D("deadline_run_trace.json")))
recs = [r for r in blob["records"] if "ttt" in r]
keys = json.load(open(D("deadline_run_queue_order.json")))["keys"]
obs = {t.key: t.credit(len(t.batches)) for t in load(D("deadline_run_trace.json"))}
Dw = [float(np.mean([r["time_left"] + r["t_get"] for r in recs if r["rank"] == w])) for w in range(W)]
out = {"observed": {"served": len(obs), "credit": sum(obs.values()), "stopped": dict(Counter(r["stopped"] for r in recs))},
       "worker_deadlines_s": Dw}
for name, f in (("reference", "reference_full_trace.json"), ("second", "compete_trace.json")):
    ts = load(D(f))
    ix = {t.key: i for i, t in enumerate(ts)}
    order = [ix[k] for k in keys]
    row = {}
    for rule, opt in (("batches_that_end", False), ("batches_that_start", True)):
        v, served, per = simulate(ts, order, None, fixed(OBSERVED_CAP), optimistic=opt, Dw=Dw)
        agree = int(sum(abs(per[i] - obs[k]) < 1e-9 for i, k in enumerate(keys) if k in obs))
        row[rule] = {"served": served, "credit": v, "equal_credit_of_87_served": agree}
    full = {t.key: t.credit(len(t.batches)) for t in ts}
    row["no_deadline"] = {"equal_credit_of_87_served": int(sum(abs(full[k] - obs[k]) < 1e-9 for k in obs))}
    out[name] = row
json.dump(out, open(os.path.join(HERE, "results", "deadline_run_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
