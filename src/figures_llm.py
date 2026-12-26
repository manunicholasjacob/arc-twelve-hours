"""Figures for the LLM measurements.

Figure 1 is the cover. It carries the result that the paper is actually about:
across a 16x range of test-time training, the model fits the demonstrations 6.5x
better while the correct answer becomes *less* likely, and splitting by whether
a task is ever solved shows the whole effect lives in the tasks the system cannot
solve.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_helpers import load_sweep, paired            # noqa: E402

INK = "#1b1b1f"
GRID = "#d9d9de"
RED = "#c2352b"
BLUE = "#2f5d8a"
GREY = "#8a8a94"
DARK = "#3f3f48"


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9, length=3, color=GRID)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def fig_overfit(sweep_path, out):
    by, S, common = paired(load_sweep(sweep_path))
    hits = {a: {k: bool(by[a][k].get("any_correct")) for k in common} for a in S}
    ever = {k: any(hits[a][k] for a in S) for k in common}
    solv = [k for k in common if ever[k]]
    hope = [k for k in common if not ever[k]]
    x = np.array([8 * a for a in S], dtype=float)

    loss = np.array([np.median([by[a][k]["ttt"]["train_loss"] for k in common]) for a in S])
    ns = np.array([np.mean([by[a][k]["truth_nll"]["mean"] for k in solv]) for a in S])
    nh = np.array([np.mean([by[a][k]["truth_nll"]["mean"] for k in hope]) for a in S])
    se_s = np.array([np.std([by[a][k]["truth_nll"]["mean"] for k in solv], ddof=1)
                     / np.sqrt(len(solv)) for a in S])
    se_h = np.array([np.std([by[a][k]["truth_nll"]["mean"] for k in hope], ddof=1)
                     / np.sqrt(len(hope)) for a in S])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.8, 4.9), dpi=200,
                                 gridspec_kw={"width_ratios": [1, 1.15]})
    style(a1); style(a2)

    a1.plot(x, loss, "o-", color=BLUE, lw=2.2, ms=6)
    a1.set_xscale("log"); a1.set_yscale("log")
    a1.set_xticks(x); a1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a1.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    a1.set_xlabel("test-time training samples", fontsize=10, color=INK)
    a1.set_ylabel("training loss on the demonstrations", fontsize=10, color=BLUE)
    a1.set_title("Training loss on the demonstrations",
                 fontsize=12, color=INK, loc="left", pad=8)
    a1.annotate(f"{loss[0]:.3f}", (x[0], loss[0]), textcoords="offset points",
                xytext=(6, 8), fontsize=8.5, color=BLUE)
    a1.annotate(f"{loss[-1]:.4f}", (x[-1], loss[-1]), textcoords="offset points",
                xytext=(-10, -14), fontsize=8.5, color=BLUE)

    a2.errorbar(x, nh, yerr=se_h, fmt="o-", color=RED, lw=2.4, ms=6, capsize=3,
                label=f"never solved at any budget (n={len(hope)})")
    a2.errorbar(x, ns, yerr=se_s, fmt="s-", color=BLUE, lw=2.4, ms=6, capsize=3,
                label=f"solved at some budget (n={len(solv)})")
    a2.set_xscale("log")
    a2.set_xticks(x); a2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a2.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_xlabel("test-time training samples", fontsize=10, color=INK)
    a2.set_ylabel("$-\\log p$ of the CORRECT grid\n(lower is better)", fontsize=10, color=INK)
    a2.set_title("Likelihood of the correct output, by group",
                 fontsize=12, color=INK, loc="left", pad=8)
    a2.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)
    # p = 0.012 is the paired Wilcoxon test from 16 to 128 samples (experiments.sweep,
    # section 6), so the label quotes the change over the same span. Until 12 Oct
    # 2026 it quoted the 16-to-256 change (+7.1) next to the 16-to-128 p-value.
    i128 = int(np.where(x == 128)[0][0])
    a2.annotate(f"+{nh[i128]-nh[0]:.1f} nats, 16 to 128\np = 0.012", (x[i128], nh[i128]),
                textcoords="offset points", xytext=(8, -62), fontsize=9, color=RED)

    fig.text(0.012, 0.015,
             "21 ARC-AGI-2 evaluation tasks, paired across every budget. Likelihood of the true "
             "grid under the adapted model, averaged over 8 augmentations.",
             fontsize=8, color="#5a5a63")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_roofline(sweep_path, trace_path, out):
    sweep = load_sweep(sweep_path)
    trace = json.load(open(trace_path))["records"]
    s16 = {r["key"]: r for r in sweep if r["sweep_aug"] == 16}
    tr = {r["key"]: r for r in trace}
    keys = sorted(set(s16) & set(tr))
    tok = np.array([s16[k]["ttt"]["prompt_tokens"] for k in keys], float)
    a100 = np.array([s16[k]["ttt"]["seconds"] for k in keys], float)
    l4 = np.array([tr[k]["ttt"]["seconds"] for k in keys], float)

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=200)
    style(ax)
    grid = np.linspace(tok.min() * 0.9, tok.max() * 1.05, 50)
    fits = {}
    for y, col, name, mk in ((l4, RED, "L4", "o"), (a100, BLUE, "A100-40GB", "s")):
        A = np.vstack([np.ones(len(tok)), tok]).T
        c, m = np.linalg.lstsq(A, y, rcond=None)[0]
        r2 = 1 - ((y - (c + m * tok)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        fits[name] = (c, m, r2)
        ax.scatter(tok, y, s=42, color=col, marker=mk, zorder=3, alpha=0.9)
        ax.plot(grid, c + m * grid, color=col, lw=1.8, alpha=0.75,
                label=f"{name}:  {c:.0f} + {m:.4f}$\\cdot$tokens   $R^2$={r2:.3f}")
    ax.set_xlabel("prompt tokens", fontsize=10.5, color=INK)
    ax.set_ylabel("test-time training seconds\n(identical 128-sample workload)",
                  fontsize=10.5, color=INK)
    ax.set_title("Training time against prompt length, same workload",
                 fontsize=12, color=INK, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    # Caption computed from the fits (12 Oct 2026: the hard-coded caption said
    # "15 tasks" and "15.5x" from an earlier partial run; experiments.twostage
    # prints the same quantities).
    ca, ma, _ = fits["A100-40GB"]
    cl, ml, r2l = fits["L4"]
    span_a = ma * (tok.max() - tok.min())
    fixed_a = 100 - 100 * span_a / (ca + ma * tok.mean())
    fig.text(0.012, 0.015,
             f"{len(keys)} tasks, identical 128-sample training. A100 on Colab, L4 on Kaggle; "
             f"prompts up to {tok.max():.0f} tokens.",
             fontsize=8, color="#5a5a63", wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_where_time_goes(trace_path, out):
    recs = json.load(open(trace_path))["records"]
    tot = np.array([r["total_seconds"] for r in recs])
    hit = np.array([bool(r.get("any_correct")) for r in recs])
    order = np.argsort(-tot)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.3), dpi=200,
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    style(a1); style(a2)

    idx = np.arange(len(recs))
    ttt = np.array([r["ttt"]["seconds"] for r in recs])[order]
    dec = np.array([r["decode_seconds"] for r in recs])[order]
    h = hit[order]
    a1.bar(idx, ttt, color=BLUE, width=1.0, label="test-time training")
    a1.bar(idx, dec, bottom=ttt, color=GREY, width=1.0, label="decode")
    for i in idx[h]:
        a1.plot(i, (ttt + dec)[i] + 28, marker="v", color=RED, ms=3.4)
    a1.set_xlabel("tasks, sorted by cost", fontsize=10, color=INK)
    a1.set_ylabel("seconds", fontsize=10, color=INK)
    a1.set_title(f"Per-task wall clock ({len(recs)} tasks)", fontsize=12,
                 color=INK, loc="left", pad=10)
    a1.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=INK)
    a1.annotate("red = a correct candidate was produced", (len(recs) * 0.35, tot.max() * 0.82),
                fontsize=8.5, color=RED)

    share_bad = 100 * tot[~hit].sum() / tot.sum()
    task_bad = 100 * (~hit).mean()
    a2.barh([1, 0], [task_bad, share_bad], color=DARK, height=0.55)
    a2.set_yticks([0, 1])
    a2.set_yticklabels(["share of wall clock", "share of tasks"], fontsize=9.5)
    a2.set_xlabel("% for tasks that never produce a correct candidate", fontsize=10, color=INK)
    a2.set_xlim(0, 100)
    a2.set_title("Tasks with no correct candidate", fontsize=12, color=INK, loc="left", pad=10)
    for v, y in ((share_bad, 0), (task_bad, 1)):
        a2.text(v + 2, y, f"{v:.1f}%", va="center", fontsize=11, color=INK)

    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="runs/colab_ttt/ttt_sweep.jsonl")
    ap.add_argument("--trace", default="runs/reference_full/trace_all.json")
    ap.add_argument("--outdir", default="paper/figures")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    fig_overfit(a.sweep, os.path.join(a.outdir, "fig1_cover_overfit.png"))
    fig_roofline(a.sweep, a.trace, os.path.join(a.outdir, "fig3_roofline.png"))
    fig_where_time_goes(a.trace, os.path.join(a.outdir, "fig4_where_time_goes.png"))


if __name__ == "__main__":
    main()
