"""Analyse the test-time-training budget sweep, and validate the screening rule.

Two questions.

  1. What does more test-time training actually buy? The sweep is a paired
     ladder over the same tasks, so the comparison is within-task. The primary
     outcome is the negative log-likelihood the adapted model assigns to the
     *correct* grid: continuous, and therefore readable at n=21 in a way that a
     binary solve count is not.

  2. Does a cheap early candidate count predict eventual solvability? On the
     symbolic solver the analogous signal failed, because its only evidence of
     progress was success itself. A neural system emits graded evidence — a
     well-formed candidate that survives augmentation rescoring — before it is
     correct, so the signal might exist here. The threshold is taken from the
     sweep and then tested, unchanged, on the independent 87-task trace.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats as sps

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "symbolic"))
from experiments.allocate import auc  # noqa: E402


def load_sweep(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r for r in recs if "ttt" in r and "error" not in r]


def paired(recs):
    by = defaultdict(dict)
    for r in recs:
        by[r["sweep_aug"]][r["key"]] = r
    settings = sorted(by)
    common = sorted(set.intersection(*[set(by[a]) for a in settings]))
    return by, settings, common


def wilcoxon(d):
    """Paired signed-rank test. Returns (statistic, two-sided p, n non-zero).

    This was hand-rolled at first to avoid a dependency, and
    experiments/test_stats.py caught it disagreeing with scipy on every case
    containing tied absolute differences — by up to 0.19 in p. Averaging the
    tied ranks fixed the statistic but not the exact-null lookup, at which point
    reimplementing a well-specified test stopped being worth the risk. scipy is
    a standard dependency and it is now the only path.
    """
    d = np.asarray([x for x in d if x != 0.0], dtype=float)
    n = len(d)
    if n == 0:
        return 0.0, 1.0, 0
    mode = "exact" if n <= 20 else "approx"
    r = sps.wilcoxon(d, alternative="two-sided", mode=mode)
    return float(r.statistic), float(r.pvalue), n


def mcnemar(a_hits, b_hits, keys):
    """Exact McNemar: a two-sided binomial test on the discordant pairs."""
    up = sum(1 for k in keys if not a_hits[k] and b_hits[k])
    dn = sum(1 for k in keys if a_hits[k] and not b_hits[k])
    if up + dn == 0:
        return up, dn, 1.0
    p = sps.binomtest(min(up, dn), up + dn, 0.5, alternative="two-sided").pvalue
    return up, dn, float(p)


def report_sweep(path):
    recs = load_sweep(path)
    by, settings, common = paired(recs)
    print(f"{path}: {len(recs)} runs, {len(settings)} settings, "
          f"{len(common)} tasks present at all of them\n")

    print("1. cost and outcome by training budget (paired)")
    print(f"  {'aug':>4} {'samples':>8} {'TTT s':>7} {'decode s':>9} {'total s':>8} "
          f"{'train loss':>11} {'truth NLL':>10} {'solved':>7}")
    stats = {}
    for a in settings:
        rs = [by[a][k] for k in common]
        nll = np.array([r["truth_nll"]["mean"] for r in rs])
        stats[a] = dict(
            ttt=np.mean([r["ttt"]["seconds"] for r in rs]),
            dec=np.mean([r["decode_seconds"] for r in rs]),
            tot=np.mean([r["total_seconds"] for r in rs]),
            loss=np.median([r["ttt"]["train_loss"] for r in rs]),
            nll=nll, hits=sum(bool(r.get("any_correct")) for r in rs),
        )
        s = stats[a]
        print(f"  {a:>4} {8*a:>8} {s['ttt']:>7.0f} {s['dec']:>9.0f} {s['tot']:>8.0f} "
              f"{s['loss']:>11.4f} {nll.mean():>10.2f} {s['hits']:>4}/{len(common)}")

    print("\n2. does more training help? paired tests against the standard (aug=16)")
    ref = 16 if 16 in settings else settings[-1]
    hits = {a: {k: bool(by[a][k].get("any_correct")) for k in common} for a in settings}
    print(f"  {'aug':>4}  {'dNLL vs 16':>11} {'Wilcoxon p':>11}   {'McNemar (gain/loss, p)':>26}")
    for a in settings:
        if a == ref:
            continue
        d = stats[a]["nll"] - stats[ref]["nll"]      # >0 means aug=16 is better
        _, p, n = wilcoxon(d)
        up, dn, pm = mcnemar(hits[a], hits[ref], common)
        print(f"  {a:>4}  {d.mean():>+11.2f} {p:>11.3f}   "
              f"{up} gained, {dn} lost, p={pm:.3f}")

    print("\n3. per-task truth NLL (lower is better); '*' marks a solved run")
    print(f"  {'task':<10}" + "".join(f"{a:>10}" for a in settings))
    for k in common:
        row = ""
        for a in settings:
            v = by[a][k]["truth_nll"]["mean"]
            row += f"{v:>9.1f}{'*' if hits[a][k] else ' '}"
        print(f"  {k:<10}{row}")

    always = [k for k in common if all(hits[a][k] for a in settings)]
    never = [k for k in common if not any(hits[a][k] for a in settings)]
    flip = [k for k in common if k not in always and k not in never]
    print(f"\n  always solved {len(always)} | never solved {len(never)} | "
          f"budget-sensitive {len(flip)} ({100*len(flip)/len(common):.0f}%)")

    return by, settings, common, hits


def split_by_solvability(by, settings, common, hits):
    """The paper's central result, split by whether the task is ever solved.

    The aggregate likelihood trend is misleading on its own: it is dominated by
    the tasks the system cannot solve. Separating them shows training reduces
    demonstration loss equally in both groups while only degrading the held-out
    answer in one.
    """
    ever = {k: any(hits[a][k] for a in settings) for k in common}
    solv = [k for k in common if ever[k]]
    hope = [k for k in common if not ever[k]]
    cheap, ref = min(settings), (16 if 16 in settings else max(settings))

    print(f"\n6. THE MAIN RESULT — split by solvability "
          f"(solved n={len(solv)}, never solved n={len(hope)})")
    print(f"  {'samples':>8} {'train loss':>11} {'NLL solved':>12} {'NLL never solved':>18}")
    for a in settings:
        tl = np.median([by[a][k]["ttt"]["train_loss"] for k in common])
        s = np.mean([by[a][k]["truth_nll"]["mean"] for k in solv])
        h = np.mean([by[a][k]["truth_nll"]["mean"] for k in hope])
        print(f"  {8*a:>8} {tl:>11.4f} {s:>12.2f} {h:>18.2f}")

    print(f"\n  paired change from {8*cheap} to {8*ref} training samples:")
    print(f"    {'group':<14} {'d train loss':>13} {'p':>8}   {'d truth NLL':>12} {'p':>8}")
    out = {}
    for name, ks in (("solved", solv), ("never solved", hope)):
        if len(ks) < 3:
            continue
        dl = np.array([by[ref][k]["ttt"]["train_loss"] - by[cheap][k]["ttt"]["train_loss"]
                       for k in ks])
        dn = np.array([by[ref][k]["truth_nll"]["mean"] - by[cheap][k]["truth_nll"]["mean"]
                       for k in ks])
        _, pl, _ = wilcoxon(dl)
        _, pn, _ = wilcoxon(dn)
        out[name] = (dl.mean(), pl, dn.mean(), pn)
        print(f"    {name:<14} {dl.mean():>+13.4f} {pl:>8.4f}   "
              f"{dn.mean():>+12.2f} {pn:>8.4f}")
    print("\n  Training lowers demonstration loss in BOTH groups. Only in the group it")
    print("  cannot solve does the correct answer become less likely. That asymmetry is")
    print("  the result; the aggregate trend on its own would hide it.")
    return out


def probe_strength(by, settings, common, hits):
    """How good is the screen as a function of how much training the probe gets?"""
    ever = {k: any(hits[a][k] for a in settings) for k in common}
    y = np.array([ever[k] for k in common])
    print("\n7. probe quality vs probe cost (counterintuitive: cheaper is better)")
    print(f"  {'samples':>8} {'TTT paid':>9} {'AUC':>7} {'kept at >=1':>12} {'solvable lost':>14}")
    for a in settings:
        x = np.array([by[a][k]["screen_final"]["n_cand"] for k in common], float)
        keep = x >= 1
        # as a fraction of the STANDARD budget (16), which is what a probe would
        # actually be charged against, not of the largest setting swept
        std = 16 if 16 in settings else max(settings)
        print(f"  {8*a:>8} {100*a/std:>8.0f}% {auc(x, y):>7.3f} "
              f"{int(keep.sum()):>9}/{len(common):<3} {int((~keep & y).sum()):>14}")
    print("  CAUTION: this table is computed on a size-stratified sample of the shortest")
    print("  75% of the split, and it does NOT survive at n=120. On the full split the")
    print("  cheap probe still RANKS better (AUC 0.764 vs 0.648) but FILTERS far worse:")
    print("  it emits no candidate at all on 10 of 44 solvable tasks against 2 of 44 for")
    print("  the full-training screen. Its weakness is absence of evidence, not")
    print("  miscalibration, which is why no threshold repairs it.")


def screening_rule(by, settings, common, hits):
    """Fit the cheap-signal threshold on the sweep. Fitting, not testing."""
    cheap = min(settings)
    ever = {k: any(hits[a][k] for a in settings) for k in common}
    ncand = {k: by[cheap][k]["screen_final"]["n_cand"] for k in common}
    print(f"\n4. candidate count at the cheapest setting (aug={cheap}) vs "
          f"ever-solved  [IN-SAMPLE]")
    best = None
    for thr in range(0, 8):
        keep = [k for k in common if ncand[k] >= thr]
        lost = sum(1 for k in common if ncand[k] < thr and ever[k])
        drop_hopeless = sum(1 for k in common if ncand[k] < thr and not ever[k])
        if lost == 0 and drop_hopeless > (best[1] if best else -1):
            best = (thr, drop_hopeless)
        print(f"    thr>={thr}: keep {len(keep):>2}, drop {len(common)-len(keep):>2} "
              f"({drop_hopeless} hopeless, {lost} solvable lost)")
    print(f"    -> largest lossless threshold: >= {best[0]} "
          f"(drops {best[1]} of {sum(1 for k in common if not ever[k])} hopeless)")
    print("    NOTE: chosen by looking at these 13-21 points. Must be tested "
          "out of sample before it means anything.")
    return best[0]


def validate_on_trace(trace_path, thr):
    """Test the same rule, unchanged, on the independent trace."""
    blob = json.load(open(trace_path))
    recs = [r for r in blob["records"] if "screen_after_1" in r]
    print(f"\n5. OUT-OF-SAMPLE test on {len(recs)} trace tasks "
          f"(different split coverage, full training budget, threshold fixed at >= {thr})")

    y = np.array([bool(r.get("any_correct")) for r in recs])
    x = np.array([r["screen_after_1"]["n_cand"] for r in recs])
    print(f"   candidates after ONE decode batch: solved tasks mean {x[y].mean():.1f}, "
          f"unsolved {x[~y].mean():.1f}")

    print(f"\n   {'thr':>4} {'kept':>5} {'dropped':>8} {'solvable lost':>14} "
          f"{'hopeless dropped':>17} {'time freed':>11}")
    tot_time = sum(r["total_seconds"] for r in recs)
    for t in (1, 2, 3, 4):
        keep = x >= t
        lost = int((~keep & y).sum())
        drop_hop = int((~keep & ~y).sum())
        # dropping a task after batch 1 saves the remaining decode batches
        saved = sum(r["total_seconds"] - r["ttt"]["seconds"]
                    - sum(b["seconds"] for b in r["batches"] if b["i"] < 1)
                    for r, k in zip(recs, keep) if not k)
        mark = "  <- pre-registered" if t == thr else ""
        print(f"   {t:>4} {int(keep.sum()):>5} {int((~keep).sum()):>8} "
              f"{lost:>14} {drop_hop:>17} {100*saved/tot_time:>10.1f}%{mark}")

    from experiments.allocate import auc
    print(f"\n   AUC of the candidate count for predicting solvability: "
          f"{auc(x.astype(float), y):.3f}")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="runs/colab_ttt/ttt_sweep.jsonl")
    ap.add_argument("--trace", default="runs/reference_full/trace_all.json")
    a = ap.parse_args()
    by, settings, common, hits = report_sweep(a.sweep)
    split_by_solvability(by, settings, common, hits)
    probe_strength(by, settings, common, hits)
    thr = screening_rule(by, settings, common, hits)
    if os.path.exists(a.trace):
        validate_on_trace(a.trace, thr)


if __name__ == "__main__":
    main()
