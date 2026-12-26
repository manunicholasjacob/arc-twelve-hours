"""E3 (staged screening on single-output tasks) and E4 (intervals on the writeup's headline numbers).

Pre-registered in prereg/PREREGISTRATION_3.md. Every input is a trace copied into data/.

    python src/e3_e4_intervals.py
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, linregress
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda f: os.path.join(HERE, "data", f)
B = 2000
RNG = np.random.default_rng(20261224)


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def boot(stat, n, b=B):
    vals = []
    for _ in range(b):
        idx = RNG.integers(0, n, n)
        v = stat(idx)
        if v is not None and not np.isnan(v):
            vals.append(v)
    v = np.array(vals)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def recs(name):
    return [r for r in json.load(open(D(name)))["records"] if "ttt" in r]


# ---------------------------------------------------------------- kgmon credit, group-indexed

def group_index(batches):
    seen = defaultdict(int)
    out = []
    for b in batches:
        ti = b["cands"][0]["test_idx"] if b["cands"] else -1
        out.append((b, seen[ti]))
        seen[ti] += 1
    return out


def task_credit(r, rule="kgmon", oracle=False):
    by_test = defaultdict(lambda: defaultdict(list))
    for b, g in group_index(r["batches"]):
        if g >= 4:
            continue
        for c in b["cands"]:
            by_test[c["test_idx"]][c["hash"]].append(c)
    nt = r.get("n_test") or 1
    ok = 0
    for groups in by_test.values():
        if oracle:
            ok += any(c.get("correct") for cs in groups.values() for c in cs)
            continue
        sc = []
        for cs in groups.values():
            n = len(cs)
            aug = float(np.mean([np.mean(c["aug"]) for c in cs]))
            beam = float(np.mean([c["beam"] for c in cs]))
            s = n - aug if rule == "kgmon" else (3 - beam) * n + 8 * (3 - aug)
            sc.append((s, any(c.get("correct") for c in cs)))
        sc.sort(key=lambda x: -x[0])
        ok += any(cor for _, cor in sc[:2])
    return ok / nt


def main():
    out = {}
    ref = recs("reference_full_trace.json")
    stg = recs("staged_full_trace.json")
    N = len(ref)
    print(f"reference {N} tasks, staged {len(stg)} tasks")

    # ================================================================ E3
    sk = {r["key"]: r for r in stg}
    print("\nE3. staged vs reference")
    for label, keep in (("all tasks", lambda r: True),
                        ("single-output tasks (probe bug-free)", lambda r: (r.get("n_test") or 1) == 1),
                        ("multi-output tasks (probe saw output 0 only)", lambda r: (r.get("n_test") or 1) > 1)):
        rr = [r for r in ref if keep(r) and r["key"] in sk]
        rh = np.array([bool(r.get("any_correct")) for r in rr])
        sh = np.array([bool(sk[r["key"]].get("any_correct")) for r in rr])
        gain = int((sh & ~rh).sum())
        loss = int((rh & ~sh).sum())
        p = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
        lf, lo, hi = wilson(loss, int(rh.sum()))
        rsec = sum(r["total_seconds"] for r in rr)
        ssec = sum(sk[r["key"]]["total_seconds"] for r in rr)
        promoted = [bool(sk[r["key"]].get("screen_decision", {}).get("promoted", True)) for r in rr]
        screened_solvable = int(sum(1 for h, pr in zip(rh, promoted) if h and not pr))
        print(f"  {label}: n={len(rr)}  ref solves {int(rh.sum())}  staged {int(sh.sum())}  "
              f"gained {gain} lost {loss} (exact p {p:.4f})  lost fraction {lf:.3f} "
              f"[{lo:.3f}, {hi:.3f}]  screened-out solvable {screened_solvable}  "
              f"wall clock {100*(ssec/rsec-1):+.1f}%  verdict(>20% lost) "
              f"{'NEGATIVE' if lf > 0.20 else 'not negative'}")
        out.setdefault("e3", {})[label] = {
            "n": len(rr), "ref": int(rh.sum()), "staged": int(sh.sum()), "gained": gain,
            "lost": loss, "p": p, "lost_fraction": [lf, lo, hi],
            "screened_solvable": screened_solvable, "wall_clock_change": ssec / rsec - 1}

    # ================================================================ E4
    print("\nE4. intervals on the writeup's headline numbers (reference trace, n = 120)")
    tot = np.array([r["total_seconds"] for r in ref])
    ttt = np.array([r["ttt"]["seconds"] for r in ref])
    ptok = np.array([r["ttt"].get("prompt_tokens", 0) for r in ref], dtype=float)
    hit = np.array([bool(r.get("any_correct")) for r in ref])

    share = lambda i: tot[i][~hit[i]].sum() / tot[i].sum()
    v = share(np.arange(N))
    lo, hi = boot(share, N)
    print(f"  wall clock on tasks with no correct candidate: {100*v:.1f}% [{100*lo:.1f}, {100*hi:.1f}]")
    out["e4_share_never"] = [v, lo, hi]

    for name, x in (("total seconds", tot), ("prompt tokens", ptok), ("TTT seconds", ttt)):
        f = lambda i, x=x: roc_auc_score(hit[i], x[i]) if 0 < hit[i].sum() < len(i) else None
        a = f(np.arange(N))
        lo, hi = boot(f, N)
        print(f"  AUC {name:<14} {a:.3f} [{lo:.3f}, {hi:.3f}]")
        out[f"e4_auc_{name}"] = [a, lo, hi]

    q = np.argsort(np.argsort(tot)) * 4 // N
    for k in range(4):
        m = q == k
        p, lo, hi = wilson(int(hit[m].sum()), int(m.sum()))
        print(f"  cost quartile {k+1}: solved {int(hit[m].sum())}/{int(m.sum())} "
              f"({100*p:.0f}% [{100*lo:.0f}, {100*hi:.0f}]), {100*tot[m].sum()/tot.sum():.1f}% of wall clock")

    dep = np.array([task_credit(r) for r in ref])
    orc = np.array([task_credit(r, oracle=True) for r in ref])
    pm = np.array([task_credit(r, rule="probmul") for r in ref])
    print(f"  deployed credit {dep.sum():.2f} = {100*dep.mean():.2f}%, oracle {orc.sum():.2f} "
          f"= {100*orc.mean():.2f}%")
    h = lambda i: 100 * (orc[i].mean() - dep[i].mean())
    lo, hi = boot(h, N)
    print(f"  selection headroom {h(np.arange(N)):.2f} points [{lo:.2f}, {hi:.2f}]")
    out["e4_headroom"] = [h(np.arange(N)), lo, hi]
    g = lambda i: 100 * (pm[i].mean() - dep[i].mean())
    lo, hi = boot(g, N)
    print(f"  probmul replay gain {g(np.arange(N)):+.2f} points [{lo:+.2f}, {hi:+.2f}]")
    out["e4_probmul_gain"] = [g(np.arange(N)), lo, hi]

    # ---- training ladder: never-solved likelihood change, 16 -> 128 samples
    sweep = [json.loads(l) for l in open(D("ttt_sweep.jsonl")) if l.strip()]
    by = defaultdict(dict)
    for s in sweep:
        by[s["key"]][s["sweep_aug"]] = s
    keys = sorted(by)
    budgets = sorted({b for k in keys for b in by[k]})
    print(f"  TTT ladder: {len(keys)} tasks, budgets (aug) {budgets}")
    solved_any = {k: any(bool(by[k][b].get("any_correct")) for b in by[k]) for k in keys}
    lo_b, hi_b = 2, 16          # 16 -> 128 samples is aug 2 -> 16
    for grp, want in (("never solved", False), ("solved at some budget", True)):
        ks = [k for k in keys if solved_any[k] == want and lo_b in by[k] and hi_b in by[k]]
        dl = np.array([by[k][hi_b]["truth_nll"]["mean"] - by[k][lo_b]["truth_nll"]["mean"] for k in ks])
        if len(dl):
            f = lambda i, dl=dl: float(dl[i].mean())
            lo, hi = boot(f, len(dl))
            print(f"    {grp:<22} n={len(dl):>2}  mean d(NLL of truth) {dl.mean():+.2f} nats "
                  f"[{lo:+.2f}, {hi:+.2f}]")
            out[f"e4_dnll_{grp}"] = [float(dl.mean()), lo, hi, len(dl)]

    # ---- roofline: identical 128-sample TTT on L4 (trace) and A100 (sweep, aug 16)
    s16 = {r["key"]: r for r in sweep if r.get("sweep_aug") == 16 and "ttt" in r}
    tr = {r["key"]: r for r in ref}
    ks = sorted(set(s16) & set(tr))
    tok = np.array([s16[k]["ttt"]["prompt_tokens"] for k in ks], float)
    a100 = np.array([s16[k]["ttt"]["seconds"] for k in ks], float)
    l4 = np.array([tr[k]["ttt"]["seconds"] for k in ks], float)

    def fit(i, y):
        A = np.vstack([np.ones(len(i)), tok[i]]).T
        c, m = np.linalg.lstsq(A, y[i], rcond=None)[0]
        pr = c + m * tok[i]
        r2 = 1 - ((y[i] - pr) ** 2).sum() / ((y[i] - y[i].mean()) ** 2).sum()
        return c, m, r2
    al = np.arange(len(ks))
    for name, y in (("L4", l4), ("A100", a100)):
        c, m, r2 = fit(al, y)
        lo, hi = boot(lambda i, y=y: fit(i, y)[2], len(ks))
        print(f"  roofline {name:<5} n={len(ks)} seconds = {c:.1f} + {m:.4f} tok, R2 {r2:.3f} [{lo:.3f}, {hi:.3f}]")
        out[f"e4_fit_{name}"] = [c, m, r2, lo, hi]
    ratio = lambda i: fit(i, l4)[1] / fit(i, a100)[1] if fit(i, a100)[1] > 0 else None
    lo, hi = boot(ratio, len(ks))
    print(f"  length-sensitivity ratio L4/A100 {ratio(al):.1f}x [{lo:.1f}, {hi:.1f}] "
          f"(resamples with a non-positive A100 slope dropped)")
    out["e4_ratio"] = [ratio(al), lo, hi]

    json.dump(out, open(os.path.join(HERE, "results", "e3_e4.json"), "w"), indent=1, default=float)
    print("\nwrote results/e3_e4.json")


if __name__ == "__main__":
    main()
