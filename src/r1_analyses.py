"""Robustness, cross-fit, policy, run-to-run, scorer and ladder analyses. Exploratory unless stated; none of these were
pre-registered. Writes results/r1.json.

    python src/r1_analyses.py
"""
from __future__ import annotations

import heapq
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvarc_deadline import (ALPHA, R_GRID, R_NOMINAL, SHARES, W, controller, evaluate,  # noqa: E402
                            fixed, load, predicted_cap, simulate)
from e3_e4_intervals import task_credit, group_index  # noqa: E402
from grid_hash import trace_hash  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda f: os.path.join(HERE, "data", f)
SEED = 20261225
OUT = {}


def logged(tasks, order_file):
    ix = {t.key: i for i, t in enumerate(tasks)}
    return [ix[k] for k in json.load(open(D(order_file)))["keys"] if k in ix]


def hyp(tasks, order):
    """H1, H4 pass counts and H2 medians for one trace and one queue order."""
    h1 = h4 = 0
    half, dbl = [], []
    for s in SHARES:
        e = evaluate(tasks, order, s)
        vb = e["v_best"]
        h1 += e["v_pred"] is not None and e["v_pred"] >= 0.95 * vb
        h4 += e["v_ctrl"] >= 0.95 * vb
        g = np.array(sorted(e["grid"]))
        at = lambda x: e["grid"][float(g[int(np.argmin(np.abs(np.log(g) - np.log(x))))])]
        if vb:
            half.append(at(e["r_best"] / 2) / vb)
            dbl.append(at(e["r_best"] * 2) / vb)
    return int(h1), int(h4), float(np.median(half)), float(np.median(dbl))


# ------------------------------------------------------------------ simulator with task-aware policies

def sim2(tasks, order, Dl, cap_task, admit=None):
    """Like nvarc_deadline.simulate, but the cap may depend on the task (its TTT time is known once
    training ends) and an admission rule may skip a task without spending time."""
    free = [(0.0, w) for w in range(W)]
    heapq.heapify(free)
    n = len(order)
    tot, served = 0.0, 0
    for pos, idx in enumerate(order):
        t0, w = heapq.heappop(free)
        if t0 >= Dl:
            heapq.heappush(free, (t0, w))
            continue
        tk = tasks[idx]
        if admit is not None and not admit(tk, t0, n - pos, Dl):
            heapq.heappush(free, (t0, w))
            continue
        cap = cap_task(tk, t0, n - pos, Dl)
        k = tk.n_run(cap)
        kc = k
        while k > 0 and t0 + tk.end[k - 1] > Dl:
            k -= 1
        served += 1
        tot += tk.credit(k)
        used = tk.end[k - 1] if k else tk.over + tk.ttt
        if k < kc:
            used = max(used, Dl - t0)
        heapq.heappush(free, (t0 + used, w))
    return tot, served


def main():
    ref = load(D("reference_full_trace.json"))
    cmp_ = load(D("compete_trace.json"))
    oref = logged(ref, "reference_queue_order.json")
    ocmp = logged(cmp_, "compete_queue_order.json")
    N = len(ref)
    rng = np.random.default_rng(SEED)

    # ---------------- M1: robustness of H1/H2/H4 over orders and a second run
    r = {"reference_logged": hyp(ref, oref), "compete_logged": hyp(cmp_, ocmp)}
    orders = []
    for _ in range(200):
        o = list(range(N))
        rng.shuffle(o)
        orders.append(o)
    rr = [hyp(ref, o) for o in orders]
    rc = [hyp(cmp_, o) for o in orders]
    for name, res in (("reference_random200", rr), ("compete_random200", rc)):
        h1 = np.array([x[0] for x in res])
        h4 = np.array([x[1] for x in res])
        rev = np.array([x[2] < x[3] for x in res])
        r[name] = {"h1_dist": np.bincount(h1, minlength=9).tolist(), "h1_ge6": float((h1 >= 6).mean()),
                   "h1_median": float(np.median(h1)), "h4_median": float(np.median(h4)),
                   "h4_ge6": float((h4 >= 6).mean()), "h2_reversed": float(rev.mean()),
                   "half_median": float(np.median([x[2] for x in res])),
                   "double_median": float(np.median([x[3] for x in res]))}
    OUT["robust"] = r
    print("M1 robustness:", json.dumps(r, indent=1))

    # ---------------- M2: cross-fitted comparator (choose best ratio on half, evaluate on the other)
    cf = {}
    for s in SHARES:
        ratios_pred, ratios_nom = [], []
        for _ in range(100):
            perm = rng.permutation(N)
            A, B = sorted(perm[: N // 2].tolist()), sorted(perm[N // 2:].tolist())
            A = [i for i in oref if i in set(A)]
            B = [i for i in oref if i in set(B)]
            Da, Db = s * len(A) / W, s * len(B) / W
            va = [simulate(ref, A, Da, fixed(x * s))[0] for x in R_GRID]
            rA = R_GRID[int(np.argmax(va))]
            vB = simulate(ref, B, Db, fixed(rA * s))[0]
            cB = predicted_cap(ref, B, s)
            vP = simulate(ref, B, Db, fixed(cB))[0] if cB is not None else 0.0
            vN = simulate(ref, B, Db, fixed(R_NOMINAL * s))[0]
            if vB > 0:
                ratios_pred.append(vP / vB)
                ratios_nom.append(vN / vB)
        cf[s] = {"pred_over_crossfit_median": float(np.median(ratios_pred)),
                 "pred_ge95_share": float(np.mean(np.array(ratios_pred) >= 0.95)),
                 "nominal_over_crossfit_median": float(np.median(ratios_nom))}
    OUT["crossfit"] = cf
    print("M2 cross-fit:", json.dumps(cf, indent=1))

    # ---------------- M10: unbinding row at the competition's own share
    e720 = evaluate(ref, oref, 720)
    OUT["s720"] = {"v_best": e720["v_best"], "v_nominal": e720["v_nominal"], "v_ctrl": e720["v_ctrl"],
                   "v_pred": e720["v_pred"], "r_pred": e720["r_pred"], "served_nominal": e720["served_nominal"]}
    print("s=720:", OUT["s720"])

    # ---------------- M13: floor-aware and other policies (exploratory)
    F = float(np.mean([t.ttt + t.over for t in ref]))
    b1 = float(np.mean([t.end[0] - t.start[0] for t in ref if t.end]))
    tok = {t.key: 0 for t in ref}
    for rec in json.load(open(D("reference_full_trace.json")))["records"]:
        if "ttt" in rec:
            tok[rec["key"]] = rec["ttt"].get("prompt_tokens", 0)
    sjf = sorted(oref, key=lambda i: tok[ref[i].key])
    pol = {}
    for s in SHARES:
        Dl = s * N / W
        row = {}
        row["nominal"] = simulate(ref, oref, Dl, fixed(R_NOMINAL * s))[:2]
        row["controller_0.8"] = simulate(ref, oref, Dl, controller(Dl))[:2]
        # floor-aware controller: own training time plus the per-task share of decode time left
        fa = lambda tk, t0, left, Dk: tk.over + tk.ttt + max(0.0, (Dk - t0) * W / max(1, left) - F)
        row["floor_aware"] = sim2(ref, oref, Dl, fa)
        # admission control on top of the nominal cap: skip if this worker cannot fit training + one batch
        adm = lambda tk, t0, left, Dk: (Dk - t0) >= F + b1
        row["nominal_admission"] = sim2(ref, oref, Dl, lambda tk, t0, l, Dk: R_NOMINAL * s, adm)
        # shortest prompt first (L4 cost is linear in prompt length), nominal cap
        row["sjf_nominal"] = simulate(ref, sjf, Dl, fixed(R_NOMINAL * s))[:2]
        # Thang and Phuong style: remaining-budget share clamped to [1200, 3000] s
        tp = lambda now, left, Dk=None, Dl=Dl: float(min(3000.0, max(1200.0, (Dl - now) * W / max(1, left))))
        row["thang_phuong_like"] = simulate(ref, oref, Dl, tp)[:2]
        row["best_fixed"] = evaluate(ref, oref, s)["v_best"]
        pol[s] = row
    OUT["policies"] = {str(k): v for k, v in pol.items()}
    OUT["floor_F"], OUT["first_batch"] = F, b1
    print("M13 policies:")
    for s, row in pol.items():
        print(" ", s, {k: (round(v[0], 2) if isinstance(v, (list, tuple)) else round(v, 2)) for k, v in row.items()})

    # ---------------- M4, M10: base rate, costs, worker hours
    recs = [x for x in json.load(open(D("reference_full_trace.json")))["records"] if "ttt" in x]
    hit = np.array([bool(x["any_correct"]) for x in recs])
    tot = np.array([x["total_seconds"] for x in recs])
    wk = json.load(open(D("reference_full_trace.json")))["workers"]
    OUT["base"] = {"never_tasks": int((~hit).sum()), "never_task_share": float((~hit).mean()),
                   "cost_never": float(tot[~hit].mean()), "cost_solved": float(tot[hit].mean()),
                   "worker_hours": [w["worker_seconds"] / 3600 for w in wk],
                   "time_left_start": max(x["time_left"] for x in recs),
                   "hidden_estimate_h": 240 * tot.mean() / 4 / 3600}
    print("base:", OUT["base"])

    # ---------------- M8: run-to-run variation between the two identical-configuration runs
    crec = {x["key"]: x for x in json.load(open(D("compete_trace.json")))["records"] if "ttt" in x}
    rrec = {x["key"]: x for x in recs}
    dep_r = {k: task_credit(v) for k, v in rrec.items()}
    dep_c = {k: task_credit(v) for k, v in crec.items()}
    orc_c = {k: task_credit(v, oracle=True) for k, v in crec.items()}
    same = 0
    for k in rrec:
        hr = {c["hash"] for b in rrec[k]["batches"] for c in b["cands"]}
        hc = {c["hash"] for b in crec[k]["batches"] for c in b["cands"]}
        same += hr == hc
    ratio = np.array([crec[k]["total_seconds"] / rrec[k]["total_seconds"] for k in rrec])
    hr_ = {k: bool(v["any_correct"]) for k, v in rrec.items()}
    hc_ = {k: bool(v["any_correct"]) for k, v in crec.items()}
    ctot = np.array([crec[k]["total_seconds"] for k in rrec])
    chit = np.array([hc_[k] for k in rrec])
    OUT["run2run"] = {"credit_ref": sum(dep_r.values()), "credit_cmp": sum(dep_c.values()),
                      "oracle_cmp": sum(orc_c.values()),
                      "headroom_cmp_pts": 100 * (sum(orc_c.values()) - sum(dep_c.values())) / N,
                      "identical_candidate_sets": int(same),
                      "wall_ratio_p5_p95": [float(np.percentile(ratio, 5)), float(np.percentile(ratio, 95))],
                      "solved_ref": int(sum(hr_.values())), "solved_cmp": int(sum(hc_.values())),
                      "gained": int(sum(1 for k in rrec if hc_[k] and not hr_[k])),
                      "lost": int(sum(1 for k in rrec if hr_[k] and not hc_[k])),
                      "never_task_share_cmp": float((~chit).mean()),
                      "never_time_share_cmp": float(ctot[~chit].sum() / ctot.sum())}
    q = np.argsort(np.argsort(ctot)) * 4 // N
    OUT["run2run"]["quartiles_cmp"] = [[float(100 * ctot[q == i].sum() / ctot.sum()), int(chit[q == i].sum())]
                                       for i in range(4)]
    print("M8 run-to-run:", OUT["run2run"])

    # ---------------- M5: ladder endpoints, independent grouping, solve counts
    sweep = [json.loads(l) for l in open(D("ttt_sweep.jsonl")) if l.strip()]
    by = defaultdict(dict)
    for s_ in sweep:
        by[s_["key"]][s_["sweep_aug"]] = s_
    keys = sorted(k for k in by if len(by[k]) == 5)
    budgets = sorted({b for k in keys for b in by[k]})
    ever = {k: any(by[k][b]["any_correct"] for b in budgets) for k in keys}
    lad = {"solves_by_budget": {8 * b: int(sum(by[k][b]["any_correct"] for k in keys)) for b in budgets}}
    for lab, grp in (("never_ladder", [k for k in keys if not ever[k]]), ("solved_ladder", [k for k in keys if ever[k]]),
                     ("never_ref", [k for k in keys if not rrec[k]["any_correct"]]),
                     ("solved_ref", [k for k in keys if rrec[k]["any_correct"]])):
        for hi in (16, 32):
            d = np.array([by[k][hi]["truth_nll"]["mean"] - by[k][2]["truth_nll"]["mean"] for k in grp])
            p = float(wilcoxon(d).pvalue) if len(d) > 2 and np.any(d != 0) else float("nan")
            lad[f"{lab}_16to{8*hi}"] = {"n": len(d), "mean": float(d.mean()), "median": float(np.median(d)),
                                        "rising": int((d > 0).sum()), "p": p}
    OUT["ladder"] = lad
    print("M5 ladder:", json.dumps(lad, indent=1))

    # ---------------- M6, M7: net loss and a direct test of the subset difference
    stg = {x["key"]: x for x in json.load(open(D("staged_full_trace.json")))["records"] if "ttt" in x}
    sub = {}
    for lab, f in (("all", lambda r: True), ("single", lambda r: (r.get("n_test") or 1) == 1),
                   ("multi", lambda r: (r.get("n_test") or 1) > 1)):
        ks = [k for k in rrec if f(rrec[k])]
        ra = sum(rrec[k]["any_correct"] for k in ks)
        g = sum(1 for k in ks if stg[k]["any_correct"] and not rrec[k]["any_correct"])
        l = sum(1 for k in ks if rrec[k]["any_correct"] and not stg[k]["any_correct"])
        sub[lab] = {"ref": int(ra), "gained": g, "lost": l, "gross": l / ra, "net": (l - g) / ra}
    tab = [[sub["single"]["lost"], sub["single"]["ref"] - sub["single"]["lost"]],
           [sub["multi"]["lost"], sub["multi"]["ref"] - sub["multi"]["lost"]]]
    sub["fisher_lost_single_vs_multi"] = float(fisher_exact(tab)[1])
    OUT["staged"] = sub
    print("M6/M7:", sub)

    # ---------------- M9: cross-validated linear scorer, per-task, with a paired interval
    def feats(cs):
        return (np.log1p(len(cs)), float(np.mean([np.mean(c["aug"]) for c in cs])),
                float(min(np.min(c["aug"]) for c in cs)), float(np.mean([c["beam"] for c in cs])))

    def tcred(rec, w):
        byt = defaultdict(lambda: defaultdict(list))
        for b, g in group_index(rec["batches"]):
            if g < 4:
                for c in b["cands"]:
                    byt[c["test_idx"]][c["hash"]].append(c)
        ok = 0
        for groups in byt.values():
            sc = []
            for cs in groups.values():
                f = feats(cs)
                sc.append((w[0] * f[0] - w[1] * f[1] - w[2] * f[2] - w[3] * f[3], any(c.get("correct") for c in cs)))
            sc.sort(key=lambda x: -x[0])
            ok += any(c for _, c in sc[:2])
        return ok / (rec.get("n_test") or 1)
    grid = [(a, b, c, d) for a in (0.0, 0.5, 1.0, 2.0, 4.0) for b in (0.0, 0.5, 1.0) for c in (0.0, 0.5, 1.0)
            for d in (0.0, 0.25, 0.5) if not (b == c == d == 0)]
    rl = [rrec[k] for k in keys] if False else list(rrec.values())
    perm = np.random.default_rng(0).permutation(len(rl))
    folds = np.array_split(perm, 5)
    cv = np.zeros(len(rl))
    for fold in folds:
        tr = [i for i in perm if i not in set(fold.tolist())]
        best = max(grid, key=lambda w: sum(tcred(rl[i], w) for i in tr))
        for i in fold:
            cv[i] = tcred(rl[i], best)
    dep = np.array([task_credit(x) for x in rl])
    rg = np.random.default_rng(SEED)
    diffs = [float((cv[i] - dep[i]).sum()) for i in (rg.integers(0, len(rl), len(rl)) for _ in range(2000))]
    OUT["scorer_cv"] = {"cv_credit": float(cv.sum()), "deployed": float(dep.sum()), "diff": float(cv.sum() - dep.sum()),
                        "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "grid": len(grid)}
    print("M9 scorer:", OUT["scorer_cv"])

    # ---------------- M16: RMSE / MAPE; m7 dropped resamples
    s16 = {x["key"]: x for x in sweep if x.get("sweep_aug") == 16}
    ks = sorted(set(s16) & set(rrec))
    tokv = np.array([s16[k]["ttt"]["prompt_tokens"] for k in ks], float)
    out16 = {}
    for name, y in (("L4", np.array([rrec[k]["ttt"]["seconds"] for k in ks], float)),
                    ("A100", np.array([s16[k]["ttt"]["seconds"] for k in ks], float))):
        A = np.vstack([np.ones(len(ks)), tokv]).T
        c, m = np.linalg.lstsq(A, y, rcond=None)[0]
        res = y - (c + m * tokv)
        out16[name] = {"rmse": float(np.sqrt((res ** 2).sum() / (len(y) - 2))),
                       "mape": float(100 * np.mean(np.abs(res) / y)),
                       "const_mape": float(100 * np.mean(np.abs(y - y.mean()) / y)),
                       "range": [float(y.min()), float(y.max())]}
    out16["tok_max"] = float(tokv.max())
    out16["tok_max_split"] = float(max(x["ttt"]["prompt_tokens"] for x in recs))
    rng2 = np.random.default_rng(20261224)
    drop, logs = 0, []
    yL = np.array([rrec[k]["ttt"]["seconds"] for k in ks], float)
    yA = np.array([s16[k]["ttt"]["seconds"] for k in ks], float)
    for _ in range(2000):
        i = rng2.integers(0, len(ks), len(ks))
        A = np.vstack([np.ones(len(i)), tokv[i]]).T
        mL = np.linalg.lstsq(A, yL[i], rcond=None)[0][1]
        mA = np.linalg.lstsq(A, yA[i], rcond=None)[0][1]
        if mA <= 0:
            drop += 1
        else:
            logs.append(np.log(mL / mA))
    out16["ratio_dropped"] = drop
    OUT["roofline"] = out16
    print("M16:", out16)

    # ---------------- m18 partial misses; m3 saved submission vs solutions
    miss = [k for k, v in rrec.items() if task_credit(v, oracle=True) > task_credit(v)]
    OUT["misses_partial"] = [k for k in miss if task_credit(rrec[k]) > 0]
    solp = D("arc-agi_evaluation_solutions.json")
    if not os.path.exists(solp):
        print("WARNING: data/arc-agi_evaluation_solutions.json missing; skipping the submission-file check")
        OUT["submission_file_credit"] = None
        json.dump(OUT, open(os.path.join(HERE, "results", "r1.json"), "w"), indent=1, default=float)
        print("wrote results/r1.json")
        return
    sol = json.load(open(solp))
    sub_ = json.load(open(D("reference_submission.json")))
    sc = 0.0
    for k, outs in sol.items():
        ok = sum(1 for j, o in enumerate(outs) if j < len(sub_.get(k, []))
                 and trace_hash(o) in (sub_[k][j]["attempt_1"], sub_[k][j]["attempt_2"]))
        sc += ok / len(outs)
    OUT["submission_file_credit"] = sc
    print("m18 partial misses:", OUT["misses_partial"], " m3 submission.json credit:", sc)

    json.dump(OUT, open(os.path.join(HERE, "results", "r1.json"), "w"), indent=1, default=float)
    print("wrote results/r1.json")


if __name__ == "__main__":
    main()
