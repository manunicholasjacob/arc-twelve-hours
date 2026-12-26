"""Figure: credit against the cap ratio r under a binding deadline, symbolic solver vs NVARC.

    python src/fig_cap_curves.py --out <manuscript>/src/figures
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    th = json.load(open(os.path.join(HERE, "data", "theory_training.json")))
    e1 = json.load(open(os.path.join(HERE, "results", "e1_deadline_replay.json")))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, 4))

    rows = [th["rows"][i] for i in (1, 2, 3, 4)]
    for c, row in zip(cols, rows):
        g, v = np.array(row["grid"]), np.array(row["vals"])
        ax[0].plot(g, v / v.max(), color=c, lw=1.4, label=f"$B$ = {row['B']/1e6:.2g}M exp.")
    ax[0].set_title("Symbolic search, 1000 training tasks", fontsize=9)

    pts = [p for p in e1["points"] if p["share"] in (250, 300, 400, 500)]
    for c, p in zip(cols, pts):
        g = np.array(sorted(float(k) for k in p["grid"]))
        v = np.array([p["grid"][str(k)] if str(k) in p["grid"] else p["grid"][repr(k)] for k in g])
        ax[1].plot(g, v / v.max(), color=c, lw=1.4, label=f"$B/N$ = {p['share']} s")
    ax[1].set_title("NVARC replay, 120 evaluation tasks", fontsize=9)

    for x in ax:
        x.set_xscale("log")
        x.axvline(1.0, color="0.6", lw=0.8, ls=":")
        x.axvline(1.67, color="0.3", lw=0.8, ls="--")
        x.set_xlabel("cap ratio $r$ = cap / ($B/N$)")
        x.set_xticks([0.25, 0.5, 1, 2, 4])
        x.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
        x.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        x.legend(frameon=False, fontsize=7, loc="lower center")
    ax[0].set_ylabel("credit / best credit")
    ax[1].text(1.72, 0.05, "NVARC's ratio", fontsize=7, color="0.3")
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_cap_curves.{ext}"), dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
