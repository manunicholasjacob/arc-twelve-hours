"""Decode-group rule, training-floor ablation, ladder tests and grid sensitivity. All exploratory except the per-budget H1 rates,
which re-read the pre-registered criterion. Writes results/r2.json.

    python src/r2_analyses.py PART      # PART in: groups boot floor ladder misc grid   (each about a minute or two)
"""
from __future__ import annotations

import copy
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvarc_deadline import R_GRID, R_NOMINAL, SHARES, W, controller, fixed, load, predicted_cap, simulate  # noqa: E402
from r1_analyses import logged, sim2  # noqa: E402
from e3_e4_intervals import group_index  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda f: os.path.join(HERE, "data", f)
OUTF = os.path.join(HERE, "results", "r2.json")
N = 120
SEED = 20261226
NORD = 200
NBOOT = 2000


def runs():
    T = {"ref": load(D("reference_full_trace.json")), "cmp": load(D("compete_trace.json"))}
    O = {"ref": logged(T["ref"], "reference_queue_order.json"), "cmp": logged(T["cmp"], "compete_queue_order.json")}
    return T, O


def orders():
    rng = np.random.default_rng(SEED)
    return [rng.permutation(N).tolist() for _ in range(NORD)]


def save(key, val):
    out = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    out[key] = val
    json.dump(out, open(OUTF, "w"), indent=1, default=float)


# ------------------------------------------------------------------ decode-group rule

def group_ends(tk):
    """Flat batch count after the first k decode groups, k = 0..4. The solver lays batches out
    group-major with one record per (group, test output), so k groups are the first k * n_test."""
    return {k: min(len(tk.batches), k * tk.n_test) for k in range(5)}


def group_cost(tk, k):
    n = group_ends(tk)[k]
    return tk.end[n - 1] if n else tk.over + tk.ttt


def k_for_share(tasks_other, s):
    """Largest k in 1..4 whose mean task cost (measured on the OTHER run) fits the share."""
    best = 1
    for k in (1, 2, 3, 4):
        if np.mean([group_cost(t, k) for t in tasks_other]) <= s:
            best = k
    return best


def group_policy(k):
    def cap(tk, t0, left, Dk):
        n = group_ends(tk)[k]
        return tk.start[n] - 1e-9 if n < len(tk.start) else 1e9
    return cap


def part_groups():
    T, O = runs()
    ords = orders()
    out = {}
    for k_run, other in (("ref", "cmp"), ("cmp", "ref")):
        ts = T[k_run]
        F_other = float(np.mean([t.ttt + t.over for t in T[other]]))
        sched = {s: k_for_share(T[other], s) for s in SHARES}
        fa = lambda tk, t0, left, Dk: tk.over + tk.ttt + max(0.0, (Dk - t0) * W / max(1, left) - F_other)
        res = {s: defaultdict(list) for s in SHARES}
        for o in [O[k_run]] + ords:
            for s in SHARES:
                Dl = s * N / W
                v = [simulate(ts, o, Dl, fixed(r * s))[0] for r in R_GRID]
                q = res[s]
                q["best"].append(max(v))
                q["nominal"].append(simulate(ts, o, Dl, fixed(R_NOMINAL * s))[0])
                q["groups"].append(sim2(ts, o, Dl, group_policy(sched[s]))[0])
                q["floor_aware_x"].append(sim2(ts, o, Dl, fa)[0])
                cs = predicted_cap(ts, o, s)
                q["critical"].append(simulate(ts, o, Dl, fixed(cs))[0] if cs is not None else 0.0)
        # paired task bootstrap of groups minus nominal, logged order (per-task credit vectors)
        rows = {}
        for s in SHARES:
            q = {x: np.array(v) for x, v in res[s].items()}
            z = lambda x: x[1:]
            rows[s] = {"logged": {x: float(v[0]) for x, v in q.items()},
                       "mean": {x: float(z(v).mean()) for x, v in q.items()},
                       "groups_win_vs_best": float(np.mean(z(q["groups"]) > z(q["best"]))),
                       "groups_within95_best": float(np.mean(z(q["groups"]) >= 0.95 * z(q["best"]))),
                       "fa_win_vs_best": float(np.mean(z(q["floor_aware_x"]) > z(q["best"]))),
                       "groups_minus_fa_mean": float((z(q["groups"]) - z(q["floor_aware_x"])).mean()),
                       "h1_rate": float(np.mean(z(q["critical"]) >= 0.95 * z(q["best"]))),
                       "k": sched[s]}
        allw = sum((np.array(res[s]["groups"][1:]) >= 0.95 * np.array(res[s]["best"][1:])).astype(int) for s in SHARES)
        beats = sum((np.array(res[s]["groups"][1:]) > np.array(res[s]["best"][1:])).astype(int) for s in SHARES)
        fa_lead = float(np.mean([np.mean(np.array(res[s]["floor_aware_x"][1:]) - np.array(res[s]["best"][1:])) for s in SHARES]))
        out[k_run] = {"rows": {str(s): r for s, r in rows.items()}, "groups_all8_within95_share": float(np.mean(allw == 8)),
                      "groups_ge7_share": float(np.mean(allw >= 7)), "groups_beats_best_median": float(np.median(beats)),
                      "fa_mean_lead_over_best": fa_lead, "schedule": sched, "floor_other": F_other}
        print(k_run, "schedule", sched, "all8", out[k_run]["groups_all8_within95_share"], "beats median",
              out[k_run]["groups_beats_best_median"], "fa lead", round(fa_lead, 2))
        for s in SHARES:
            r = rows[s]
            print(f"  {s}: logged g {r['logged']['groups']:.2f} best {r['logged']['best']:.2f} nom {r['logged']['nominal']:.2f} | "
                  f"mean g {r['mean']['groups']:.2f} best {r['mean']['best']:.2f} fa {r['mean']['floor_aware_x']:.2f} | "
                  f"win {r['groups_win_vs_best']:.3f} H1rate {r['h1_rate']:.3f}")
    save("groups", out)


def part_boot():
    """Paired task bootstrap (NBOOT resamples) of decode-group rule and floor-aware minus the 1.67 cap, random order each time."""
    T, O = runs()
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for k_run, other in (("ref", "cmp"), ("cmp", "ref")):
        ts = T[k_run]
        F_other = float(np.mean([t.ttt + t.over for t in T[other]]))
        sched = {s: k_for_share(T[other], s) for s in SHARES}
        fa = lambda tk, t0, left, Dk: tk.over + tk.ttt + max(0.0, (Dk - t0) * W / max(1, left) - F_other)
        d = {s: {"g": [], "f": []} for s in SHARES}
        for _ in range(NBOOT):
            idx = rng.integers(0, N, N).tolist()
            rng.shuffle(idx)
            for s in SHARES:
                Dl = s * N / W
                nom = simulate(ts, idx, Dl, fixed(R_NOMINAL * s))[0]
                d[s]["g"].append(sim2(ts, idx, Dl, group_policy(sched[s]))[0] - nom)
                d[s]["f"].append(sim2(ts, idx, Dl, fa)[0] - nom)
        out[k_run] = {str(s): {x: [float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                               for x, v in d[s].items()} for s in SHARES}
        out[k_run + "_resamples"] = NBOOT
        print(k_run, {s: (round(v["g"][1], 2), round(v["f"][1], 2)) for s, v in out[k_run].items()})
    save("boot_vs_nominal", out)


# ------------------------------------------------------------------ floor ablation

def variant(tasks, f):
    outl = []
    for t in tasks:
        u = copy.copy(t)
        u._credit_cache = t._credit_cache
        fl = t.over + t.ttt
        secs = [e - s for s, e in zip(t.start, t.end)]
        u.over, u.ttt = 0.0, fl * f
        a = u.ttt
        u.start, u.end = [], []
        for x in secs:
            u.start.append(a)
            a += x
            u.end.append(a)
        u.natural = a
        outl.append(u)
    return outl


def asym(tasks, order, shares):
    h, d = [], []
    g = np.log(R_GRID)
    for s in shares:
        Dl = s * N / W
        v = [simulate(tasks, order, Dl, fixed(r * s))[0] for r in R_GRID]
        b = int(np.argmax(v))
        vb = v[b]
        at = lambda x: v[int(np.argmin(np.abs(g - np.log(x))))]
        if vb:
            h.append(at(R_GRID[b] / 2) / vb)
            d.append(at(R_GRID[b] * 2) / vb)
    return float(np.median(h)), float(np.median(d))


def part_floor():
    T, O = runs()
    ords = orders()[:100]
    out = {}
    for k_run in T:
        base_nat = np.mean([t.natural for t in T[k_run]])
        for f in (1.0, 0.0):
            ts = variant(T[k_run], f)
            nat = np.mean([t.natural for t in ts])
            shares = [s * nat / base_nat for s in SHARES]
            lg = asym(ts, O[k_run], shares)
            rr = [asym(ts, o, shares) for o in ords]
            out[f"{k_run}_{f}"] = {"logged": lg, "half_median": float(np.median([x[0] for x in rr])),
                                   "double_median": float(np.median([x[1] for x in rr])),
                                   "reversed_share": float(np.mean([x[0] < x[1] for x in rr])), "orders": len(ords)}
            print(k_run, f, out[f"{k_run}_{f}"])
    save("floor", out)


# ------------------------------------------------------------------ ladder tests

def part_ladder():
    sweep = [json.loads(l) for l in open(D("ttt_sweep.jsonl")) if l.strip()]
    by = defaultdict(dict)
    for s in sweep:
        by[s["key"]][s["sweep_aug"]] = s
    keys = sorted(k for k in by if len(by[k]) == 5)
    ref = {r["key"]: r for r in json.load(open(D("reference_full_trace.json")))["records"] if "ttt" in r}
    ever = {k: any(by[k][b]["any_correct"] for b in by[k]) for k in keys}
    nll = lambda k, b: by[k][b]["truth_nll"]["mean"]
    rng = np.random.default_rng(SEED)

    def perm_p(a, b, n=20000):
        x = np.concatenate([a, b])
        obs = a.mean() - b.mean()
        cnt = 0
        for _ in range(n):
            rng.shuffle(x)
            cnt += abs(x[:len(a)].mean() - x[len(a):].mean()) >= abs(obs) - 1e-12
        return cnt / n
    out = {}
    for lab, grp, hi in (("ladder_128", ever, 16), ("ref_128", {k: bool(ref[k]["any_correct"]) for k in keys}, 16),
                         ("ladder_256", ever, 32)):
        un = np.array([nll(k, hi) - nll(k, 2) for k in keys if not grp[k]])
        so = np.array([nll(k, hi) - nll(k, 2) for k in keys if grp[k]])
        out[lab] = {"unsolved": float(un.mean()), "solved": float(so.mean()), "n": [len(un), len(so)],
                    "mw_p": float(mannwhitneyu(un, so, alternative="two-sided").pvalue), "perm_p": perm_p(un, so)}
    for hi in (16, 32):
        d = np.array([nll(k, hi) - nll(k, 2) for k in keys])
        out[f"all_{8*hi}"] = {"mean": float(d.mean()), "p": float(wilcoxon(d).pvalue), "n": len(d)}
    un = np.array([nll(k, 16) - nll(k, 2) for k in keys if not ever[k]])
    out["never_128_median"], out["never_128_rising"] = float(np.median(un)), int((un > 0).sum())
    out["start_nll"] = {"unsolved": float(np.mean([nll(k, 2) for k in keys if not ever[k]])),
                        "solved": float(np.mean([nll(k, 2) for k in keys if ever[k]]))}
    print(json.dumps(out, indent=1))
    save("ladder", out)


# ------------------------------------------------------------------ misc: per-budget H1, optimistic, cross-fit, cross-run caps, staged GPU-h, TP+SJF

def part_misc():
    T, O = runs()
    ords = orders()
    e1 = json.load(open(os.path.join(HERE, "results", "e1_deadline_replay.json")))
    opt_h1 = sum(1 for p in e1["points"] if p["optimistic"]["v_pred"] is not None
                 and p["optimistic"]["v_pred"] >= 0.95 * p["optimistic"]["v_best"])
    opt_h4 = sum(1 for p in e1["points"] if p["optimistic"]["v_ctrl"] >= 0.95 * p["optimistic"]["v_best"])
    out = {"optimistic_h1": opt_h1, "optimistic_h4": opt_h4}
    # cross-run critical caps: cap solved on the other run's costs, applied to this run
    for k_run, other in (("ref", "cmp"), ("cmp", "ref")):
        ts, to = T[k_run], T[other]
        row = {}
        for s in SHARES:
            Dl = s * N / W
            c = predicted_cap(to, list(range(N)), s)
            row[s] = simulate(ts, O[k_run], Dl, fixed(c))[0] if c is not None else None
        out[f"crossrun_caps_{k_run}"] = row
    # cross-fit with the cap solved on the selection half
    rng = np.random.default_rng(SEED)
    cf = {}
    ts, o_ref = T["ref"], O["ref"]
    for s in SHARES:
        rat = []
        for _ in range(100):
            perm = rng.permutation(N)
            A = set(perm[: N // 2].tolist())
            Al = [i for i in o_ref if i in A]
            Bl = [i for i in o_ref if i not in A]
            va = [simulate(ts, Al, s * len(Al) / W, fixed(r * s))[0] for r in R_GRID]
            rA = R_GRID[int(np.argmax(va))]
            cA = predicted_cap(ts, Al, s)
            vB = simulate(ts, Bl, s * len(Bl) / W, fixed(rA * s))[0]
            vP = simulate(ts, Bl, s * len(Bl) / W, fixed(cA))[0] if cA is not None else 0.0
            if vB > 0:
                rat.append(vP / vB)
        cf[s] = {"median": float(np.median(rat)), "pass_share": float(np.mean(np.array(rat) >= 0.95))}
    out["crossfit_selhalf"] = {str(k): v for k, v in cf.items()}
    out["crossfit_selhalf_median_pass"] = sum(1 for v in cf.values() if v["median"] >= 0.95)
    # Thang-Phuong-like rule with shortest prompt first
    tok = {}
    for rec in json.load(open(D("reference_full_trace.json")))["records"]:
        if "ttt" in rec:
            tok[rec["key"]] = rec["ttt"].get("prompt_tokens", 0)
    sjf = sorted(o_ref, key=lambda i: tok[ts[i].key])
    tp = {}
    for s in SHARES + [720]:
        Dl = s * N / W
        f = lambda now, left, Dk=None, Dl=Dl: float(min(3000.0, max(1200.0, (Dl - now) * W / max(1, left))))
        tp[s] = {"tp_sjf": simulate(ts, sjf, Dl, f)[0], "nominal_logged": simulate(ts, o_ref, Dl, fixed(R_NOMINAL * s))[0]}
    out["tp_sjf"] = {str(k): v for k, v in tp.items()}
    # staged: GPU-hours screened vs promoted
    ref = {r["key"]: r for r in json.load(open(D("reference_full_trace.json")))["records"] if "ttt" in r}
    stg = {r["key"]: r for r in json.load(open(D("staged_full_trace.json")))["records"] if "ttt" in r}
    scr = [k for k in stg if not stg[k]["screen_decision"]["promoted"]]
    pro = [k for k in stg if stg[k]["screen_decision"]["promoted"]]
    out["staged_gpuh"] = {"screened_n": len(scr), "screened_staged": sum(stg[k]["total_seconds"] for k in scr) / 3600,
                          "screened_ref": sum(ref[k]["total_seconds"] for k in scr) / 3600,
                          "promoted_n": len(pro), "promoted_staged": sum(stg[k]["total_seconds"] for k in pro) / 3600,
                          "promoted_ref": sum(ref[k]["total_seconds"] for k in pro) / 3600}
    # fourth decode group: credit with 3 groups vs 4, no deadline
    for k_run in T:
        out[f"groups3_vs4_{k_run}"] = [sum(t.credit(group_ends(t)[3]) for t in T[k_run]),
                                       sum(t.credit(len(t.batches)) for t in T[k_run])]
    print(json.dumps(out, indent=1, default=float))
    save("misc", out)


def part_grid():
    """H1 passes in the logged order when the best fixed cap is searched on coarser and finer ratio grids
    over the same range (25 points is the registered grid)."""
    T, O = runs()
    out = {}
    for k_run in T:
        ts, o = T[k_run], O[k_run]
        row = {}
        for n in (13, 25, 49, 97):
            g = np.geomspace(R_GRID[0], R_GRID[-1], n)
            row[str(n)] = sum(simulate(ts, o, s * N / W, fixed(predicted_cap(ts, o, s)))[0] >=
                              0.95 * max(simulate(ts, o, s * N / W, fixed(r * s))[0] for r in g) for s in SHARES)
        out[k_run] = row
    print(json.dumps(out))
    save("grid", out)


if __name__ == "__main__":
    {"groups": part_groups, "boot": part_boot, "floor": part_floor, "ladder": part_ladder, "misc": part_misc, "grid": part_grid}[sys.argv[1]]()
