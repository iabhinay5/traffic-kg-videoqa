# -*- coding: utf-8 -*-
"""
generate_full_router_figure.py — Fig 6: full-dataset (4,058-Q, all 5 qtypes)
comparison of no-KG baseline vs un-routed system (D) vs router-fixed system.

Sources:
  results/sync_for_report/overall_baseline_noKG_judged.csv     (baseline)
  results/sync_for_report/overall_rejudged.csv                 (un-routed system D)
  results/router_experiment/overall_kg_route-oracle_rejudged.csv
  results/router_experiment/overall_kg_route-predicted_rejudged.csv

Predicted routing is the headline bar (deployable); oracle is shown as a thin
marker on top for reference (matches how oracle-vs-predicted was reported at
the ablation level — always alongside, never in place of, the deployable number).

Usage: python scripts/stage1/generate_full_router_figure.py
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from pathlib import Path

SYNC = Path("results/sync_for_report")
ROUTER = Path("results/router_experiment")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

WEIGHTS = {"BU": 1.0, "Atr": 1.2, "ER": 1.3, "RR": 1.3, "CI": 1.5}
ORDER = ["BU", "Atr", "ER", "RR", "CI"]

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.35, "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})

COL_BASE = "#9E9E9E"
COL_ORIG = "#EF5350"
COL_ROUTER = "#2E8B57"
COL_ORACLE_MARK = "#1B5E3A"


def per_cat_acc(df):
    g = (df.groupby("qtype")
           .agg(total=("judge_score", "count"), correct=("judge_score", "sum")))
    g["acc"] = g["correct"] / g["total"] * 100
    return {q: g.loc[q, "acc"] for q in ORDER}


def weighted_overall(acc_by_cat, counts):
    num = sum(acc_by_cat[q] * WEIGHTS[q] * counts[q] for q in ORDER)
    den = sum(WEIGHTS[q] * counts[q] for q in ORDER)
    return num / den


def main():
    base = pd.read_csv(SYNC / "overall_baseline_noKG_judged.csv")
    orig = pd.read_csv(SYNC / "overall_rejudged.csv")
    oracle = pd.read_csv(ROUTER / "overall_kg_route-oracle_rejudged.csv")
    pred = pd.read_csv(ROUTER / "overall_kg_route-predicted_rejudged.csv")

    counts = {q: int((base["qtype"] == q).sum()) for q in ORDER}
    base_acc, orig_acc, oracle_acc, pred_acc = (per_cat_acc(d) for d in [base, orig, oracle, pred])

    labels = ["BU", "Attribution", "Event\nReasoning", "Reverse\nReasoning",
              "Counterfactual\nInference", "Overall\n(weighted)"]
    base_all = [base_acc[q] for q in ORDER] + [weighted_overall(base_acc, counts)]
    orig_all = [orig_acc[q] for q in ORDER] + [weighted_overall(orig_acc, counts)]
    oracle_all = [oracle_acc[q] for q in ORDER] + [weighted_overall(oracle_acc, counts)]
    pred_all = [pred_acc[q] for q in ORDER] + [weighted_overall(pred_acc, counts)]

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 6))
    ax.bar(x - width, base_all, width, color=COL_BASE, zorder=3, edgecolor="white",
           linewidth=0.5, label="No KG (baseline)")
    ax.bar(x, orig_all, width, color=COL_ORIG, zorder=3, edgecolor="white",
           linewidth=0.5, label="+ KG, un-routed (D)", hatch="///")
    bars_router = ax.bar(x + width, pred_all, width, color=COL_ROUTER, zorder=3,
                         edgecolor="white", linewidth=0.5,
                         label="+ KG, router-fixed (predicted, deployable)")

    # Oracle reference marker on top of each router bar
    ax.scatter(x + width, oracle_all, marker="_", s=420, color=COL_ORACLE_MARK,
               linewidths=2.2, zorder=4, label="+ KG, router-fixed (oracle, upper bound)")

    for i, val in enumerate(pred_all):
        ax.text(x[i] + width, val + 1.2, f"{val:.1f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=COL_ROUTER)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.axvline(x=len(ORDER) - 0.5, color="#AAAAAA", linewidth=1.0, linestyle=":")
    ax.legend(loc="lower left", framealpha=0.92, edgecolor="#CCCCCC", ncol=1, fontsize=9)
    ax.set_title("Full Dataset (4,058 Qs) — Router Fix vs. No-KG Baseline vs. Un-Routed System (D)",
                 pad=10, fontweight="bold")
    ax.text(0.99, 0.03,
            "Same Qwen2.5-VL-3B backbone, same deterministic judge (Qwen2.5-14B)\n"
            "Attribution: p<10$^{-38}$ vs baseline (McNemar); ER regression no longer detectable (n.s. vs baseline, p=0.59)\n"
            "vs un-routed system (D): overall p<10$^{-9}$, Attribution p<10$^{-23}$, ER p<3×10$^{-4}$",
            transform=ax.transAxes, fontsize=7.8, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F5F5",
                      edgecolor="#CCCCCC", alpha=0.92))
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig6_full_router.pdf")
    fig.savefig(OUT_DIR / "fig6_full_router.png")
    plt.close(fig)
    print("Saved figures/fig6_full_router.pdf and .png")

    print("\nNumbers used:")
    for name, vals in [("baseline", base_all), ("original D", orig_all),
                        ("oracle", oracle_all), ("predicted", pred_all)]:
        print(f"  {name:12s}", [round(v, 1) for v in vals])


if __name__ == "__main__":
    main()
