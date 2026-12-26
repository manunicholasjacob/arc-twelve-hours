"""Check the hand-rolled statistics against reference implementations.

The paper's claims rest on numbers produced by `auc`, `wilcoxon` and `mcnemar`
in this repository. Those were written by hand to avoid a scipy dependency in
the analysis path, which means a bug in them would silently corrupt every
p-value in the writeup. scipy and scikit-learn are available locally even though
the analysis does not import them, so there is no excuse for not checking.

    python -m experiments.test_stats
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [".", os.path.join(ROOT, "src")]
from experiments.allocate import auc                        # noqa: E402
from sweep_helpers import wilcoxon, mcnemar                 # noqa: E402


def check_auc(rng, n_trials=300):
    worst = 0.0
    for _ in range(n_trials):
        n = rng.integers(8, 60)
        y = rng.random(n) < rng.uniform(0.2, 0.8)
        if y.all() or not y.any():
            continue
        # include heavy ties: the tie handling is the part most likely to be wrong
        x = rng.integers(0, rng.integers(2, 8), size=n).astype(float)
        mine = auc(x, y)
        ref = roc_auc_score(y.astype(int), x)
        worst = max(worst, abs(mine - ref))
    return worst


def check_wilcoxon(rng, n_trials=300):
    worst = 0.0
    cases = 0
    for _ in range(n_trials):
        n = rng.integers(5, 19)                 # exact branch only
        d = rng.normal(rng.uniform(-1, 1), 1.0, size=n)
        d = np.round(d, 2)
        d = d[d != 0]
        if len(d) < 5:
            continue
        _, mine, _ = wilcoxon(d)
        ref = sps.wilcoxon(d, alternative="two-sided", mode="exact",
                           zero_method="wilcox").pvalue
        worst = max(worst, abs(mine - ref))
        cases += 1
    return worst, cases


def check_mcnemar(rng, n_trials=300):
    worst = 0.0
    for _ in range(n_trials):
        n = int(rng.integers(6, 40))
        keys = list(range(n))
        a = {k: bool(rng.random() < 0.4) for k in keys}
        b = {k: bool(rng.random() < 0.5) for k in keys}
        up, dn, mine = mcnemar(a, b, keys)
        # exact McNemar is a two-sided binomial test on the discordant pairs
        if up + dn == 0:
            ref = 1.0
        else:
            ref = sps.binomtest(min(up, dn), up + dn, 0.5,
                                alternative="two-sided").pvalue
        worst = max(worst, abs(mine - ref))
    return worst


def main():
    rng = np.random.default_rng(20260807)
    ok = True

    d = check_auc(rng)
    print(f"  AUC vs sklearn.roc_auc_score (with ties)   max |diff| = {d:.2e}")
    ok &= d < 1e-9

    d, cases = check_wilcoxon(rng)
    print(f"  Wilcoxon vs scipy exact ({cases} cases)      max |diff| = {d:.2e}")
    ok &= d < 1e-9

    d = check_mcnemar(rng)
    print(f"  McNemar vs scipy exact binomial            max |diff| = {d:.2e}")
    ok &= d < 1e-9

    # the specific numbers the paper quotes, recomputed with scipy
    print("\n  the paper's headline p-values, recomputed with scipy:")
    import json
    from sweep_helpers import load_sweep, paired
    by, S, common = paired(load_sweep(os.path.join(ROOT, "data", "ttt_sweep.jsonl")))
    hits = {a: {k: bool(by[a][k].get("any_correct")) for k in common} for a in S}
    ever = {k: any(hits[a][k] for a in S) for k in common}
    for name, ks in (("never solved", [k for k in common if not ever[k]]),
                     ("solved", [k for k in common if ever[k]])):
        dn = np.array([by[16][k]["truth_nll"]["mean"] - by[2][k]["truth_nll"]["mean"]
                       for k in ks])
        dl = np.array([by[16][k]["ttt"]["train_loss"] - by[2][k]["ttt"]["train_loss"]
                       for k in ks])
        p_nll = sps.wilcoxon(dn, alternative="two-sided", mode="exact").pvalue
        p_loss = sps.wilcoxon(dl, alternative="two-sided", mode="exact").pvalue
        _, mine_nll, _ = wilcoxon(dn)
        print(f"    {name:<13} n={len(ks):<3} dNLL {dn.mean():+6.2f} "
              f"scipy p={p_nll:.4f}  ours p={mine_nll:.4f}   "
              f"| train loss {dl.mean():+.4f} scipy p={p_loss:.4f}")

    print("\n" + ("PASS - the analysis code agrees with the references"
                  if ok else "FAIL - do not trust the reported statistics"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
