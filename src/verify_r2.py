"""Second route for the r2_analyses.py numbers. Shares no code with nvarc_deadline.py, r1_analyses.py or
r2_analyses.py: its own trace reader, vote, worker loop and group schedule. Logged order only, plus
the floor ablation's logged-order asymmetry. Compare with results/r2.json.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SH = [250, 300, 350, 400, 450, 500, 550, 600]
GRID = np.geomspace(0.25, 4.0, 25)


def read(name, order_name):
    recs = {r["key"]: r for r in json.load(open(os.path.join(HERE, "data", name)))["records"] if "ttt" in r}
    keys = json.load(open(os.path.join(HERE, "data", order_name)))["keys"]
    out = []
    for k in keys:
        r = recs[k]
        floor = r["total_seconds"] - r["decode_seconds"]          # overhead + training
        t, st, en = floor, [], []
        for b in r["batches"]:
            st.append(t)
            t += b["seconds"]
            en.append(t)
        out.append({"r": r, "floor": floor, "st": st, "en": en, "nt": r.get("n_test") or 1})
    return out


def vote(r, nb):
    g = {}
    for b in r["batches"][:nb]:
        for c in b["cands"]:
            g.setdefault(c["test_idx"], {}).setdefault(c["hash"], []).append(c)
    ok = 0
    for d in g.values():
        rows = sorted(((len(cs) - np.mean([np.mean(c["aug"]) for c in cs]), any(c.get("correct") for c in cs))
                       for cs in d.values()), key=lambda x: -x[0])
        ok += any(c for _, c in rows[:2])
    return ok / (r.get("n_test") or 1)


def run(tasks, D, nbatches):
    """nbatches(task, t0, left) -> batches the policy allows; deadline keeps batches that end by D."""
    clock = [0.0] * 4
    tot = 0.0
    n = len(tasks)
    for pos, t in enumerate(tasks):
        w = min(range(4), key=lambda i: (clock[i], i))
        t0 = clock[w]
        if t0 >= D:
            continue
        k = nbatches(t, t0, n - pos)
        kc = k
        while k and t0 + t["en"][k - 1] > D:
            k -= 1
        tot += vote(t["r"], k)
        used = t["en"][k - 1] if k else t["floor"]
        if k < kc:
            used = max(used, D - t0)
        clock[w] = t0 + used
    return tot


def by_cap(c):
    return lambda t, t0, left: sum(1 for s in t["st"] if s <= c)


def main():
    runs = {"ref": read("reference_full_trace.json", "reference_queue_order.json"),
            "cmp": read("compete_trace.json", "compete_queue_order.json")}
    gcost = lambda t, k: t["en"][min(len(t["en"]), k * t["nt"]) - 1] if min(len(t["en"]), k * t["nt"]) else t["floor"]
    out = {}
    for name, other in (("ref", "cmp"), ("cmp", "ref")):
        ts = runs[name]
        res = {}
        for s in SH:
            D = s * 120 / 4
            k = max([1] + [kk for kk in (1, 2, 3, 4) if np.mean([gcost(t, kk) for t in runs[other]]) <= s])
            grp = run(ts, D, lambda t, t0, left, k=k: min(len(t["en"]), k * t["nt"]))
            best = max(run(ts, D, by_cap(r * s)) for r in GRID)
            nom = run(ts, D, by_cap(1.67 * s))
            res[s] = {"k": k, "groups": grp, "best": best, "nominal": nom}
        out[name] = res
        print(name, {s: (v["k"], round(v["groups"], 2), round(v["best"], 2), round(v["nominal"], 2)) for s, v in res.items()})
    # floor ablation, logged order: remove the floor and rescale budgets to the same share of mean cost
    for name in runs:
        ts = runs[name]
        nat = np.mean([t["en"][-1] if t["en"] else t["floor"] for t in ts])
        z = []
        for t in ts:
            u = dict(t)
            u["st"] = [x - t["floor"] for x in t["st"]]
            u["en"] = [x - t["floor"] for x in t["en"]]
            u["floor"] = 0.0
            z.append(u)
        nat0 = np.mean([t["en"][-1] if t["en"] else 0.0 for t in z])
        h, d = [], []
        for s in SH:
            s0 = s * nat0 / nat
            D = s0 * 120 / 4
            v = [run(z, D, by_cap(r * s0)) for r in GRID]
            b = int(np.argmax(v))
            at = lambda x: v[int(np.argmin(np.abs(np.log(GRID) - np.log(x))))]
            h.append(at(GRID[b] / 2) / v[b])
            d.append(at(GRID[b] * 2) / v[b])
        out[f"floor0_{name}"] = [float(np.median(h)), float(np.median(d))]
        print("floor 0", name, round(np.median(h), 3), round(np.median(d), 3))
    json.dump(out, open(os.path.join(HERE, "results", "verify_r2.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
