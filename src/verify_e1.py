"""Second, independent computation of the E1 point estimates (shares no code with nvarc_deadline.py).

Different structure on purpose: per-task batch end times are rebuilt from the raw JSON, workers are
simulated with a plain list scan instead of a heap, and the vote is re-implemented. Prints the
nominal, controller, critical-cap and best-grid credits per budget and compares them with
results/e1_deadline_replay.json.
"""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vote_credit(rec, nb):
    groups = {}
    for b in rec["batches"][:nb]:
        for c in b["cands"]:
            groups.setdefault(c["test_idx"], {}).setdefault(c["hash"], []).append(c)
    nt = rec.get("n_test") or 1
    ok = 0
    for g in groups.values():
        rows = []
        for cs in g.values():
            m = sum(sum(c["aug"]) / len(c["aug"]) for c in cs) / len(cs)
            rows.append((len(cs) - m, any(c.get("correct") for c in cs)))
        rows.sort(key=lambda x: x[0], reverse=True)
        ok += 1 if (rows[:1] and rows[0][1]) or (len(rows) > 1 and rows[1][1]) else 0
    return ok / nt


def main():
    recs = [r for r in json.load(open(os.path.join(HERE, "data", "reference_full_trace.json")))["records"]
            if "ttt" in r]
    keyed = {r["key"]: r for r in recs}
    order = [keyed[k] for k in json.load(open(os.path.join(HERE, "data", "reference_queue_order.json")))["keys"]]
    tasks = []
    for r in order:
        pre = r["total_seconds"] - r["ttt"]["seconds"] - r["decode_seconds"]
        t = pre + r["ttt"]["seconds"]
        starts, ends = [], []
        for b in r["batches"]:
            starts.append(t)
            t += b["seconds"]
            ends.append(t)
        tasks.append((r, pre + r["ttt"]["seconds"], starts, ends))

    def run(D, capf):
        clock = [0.0, 0.0, 0.0, 0.0]
        total, served = 0.0, 0
        n = len(tasks)
        for pos, (r, floor, st, en) in enumerate(tasks):
            w = min(range(4), key=lambda i: (clock[i], i))
            t0 = clock[w]
            if t0 >= D:
                continue
            cap = capf(t0, n - pos, D)
            k = sum(1 for s in st if s <= cap)
            k_cap = k
            while k and t0 + en[k - 1] > D:
                k -= 1
            served += 1
            total += vote_credit(r, k)
            used = en[k - 1] if k else floor
            if k < k_cap:
                used = max(used, D - t0)
            clock[w] = t0 + used
        return total, served

    e1 = json.load(open(os.path.join(HERE, "results", "e1_deadline_replay.json")))
    bad = 0
    for p in e1["points"]:
        s = p["share"]
        D = s * 120 / 4
        nom = run(D, lambda t, left, D: 1.67 * s)
        ctl = run(D, lambda t, left, D: min(1800.0, max(120.0, 0.8 * (D - t) * 4 / max(1, left))))
        crit = run(D, lambda t, left, D: p["r_pred"] * s) if p["r_pred"] else (float("nan"), 0)
        best = max(run(D, lambda t, left, D, r=float(r): r * s)[0] for r in p["grid"])
        row = [(nom[0], p["v_nominal"]), (ctl[0], p["v_ctrl"]), (best, p["v_best"])]
        if p["r_pred"]:
            row.append((crit[0], p["v_pred"]))
        ok = all(abs(a - b) < 1e-6 for a, b in row)
        bad += not ok
        print(f"s={s}: nominal {nom[0]:.2f}/{nom[1]} controller {ctl[0]:.2f}/{ctl[1]} "
              f"critical {crit[0]:.2f} best {best:.2f}  {'MATCH' if ok else 'MISMATCH'}")
    print("all match" if not bad else f"{bad} budgets mismatch")
    full = sum(vote_credit(r, len(r["batches"])) for r in recs)
    print(f"uncapped credit {full:.2f}")


if __name__ == "__main__":
    main()
