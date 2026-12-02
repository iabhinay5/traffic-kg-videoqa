# -*- coding: utf-8 -*-
"""
generate_router_figure.py — Fig 5: question-type-aware router recovers the
YOLO-dilution loss from the ablation (fig2_ablation.pdf, condition D).

Sources (already copied locally from the server):
  results/ablation/ablation_FT_router-oracle_rejudged.csv
  results/ablation/ablation_FT_router-predicted_rejudged.csv

Both conditions share the SAME A/B/C/D data (verified zero mismatches,
see scripts/stage1/stats_router.py) — this figure reads A-D from the oracle file
and E from both files.

Usage: python scripts/stage1/generate_router_figure.py
"""

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from pathlib import Path

RESULTS_DIR = Path("results/ablation")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 9.5, "ytick.labelsize": 10, "legend.fontsize": 9.5,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.35, "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})

COL_A, COL_B, COL_C, COL_D = "#9E9E9E", "#64B5F6", "#1565C0", "#EF5350"
COL_E = "#2E8B57"   # router — sea green, matches "ours" colour in fig1
COL_POS = "#2E8B57"


def acc_table(df):
    g = (df.groupby("condition")
           .agg(total=("judge_score", "count"), correct=("judge_score", "sum")))
    g["acc"] = g["correct"] / g["total"] * 100
    return g


def main():
    oracle = acc_table(pd.read_csv(RESULTS_DIR / "ablation_FT_router-oracle_rejudged.csv"))
    pred = acc_table(pd.read_csv(RESULTS_DIR / "ablation_FT_router-predicted_rejudged.csv"))

    order = ["A_FT", "B_ColorOnly_FT", "C_ColorRoad_FT", "D_FullKGv3",
              "E_RouterOracle_FT", "E_RouterPredicted_FT"]
    labels = ["A: No KG\n(baseline)", "B: + Building\nColour",
              "C: + Road Marking\n(pixel-only)", "D: Full KG\n(+ YOLO, no router)",
              "E: Full KG\n+ oracle router", "E: Full KG\n+ predicted router"]
    acc = [oracle.loc[c, "acc"] if c in oracle.index else pred.loc[c, "acc"] for c in order]
    colors = [COL_A, COL_B, COL_C, COL_D, COL_E, COL_E]
    hatches = ["", "", "", "///", "", ".."]

    fig, ax = plt.subplots(figsize=(11, 5.8))
    bars = ax.bar(labels, acc, color=colors, width=0.6, edgecolor="white",
                  linewidth=0.8, zorder=3, hatch=hatches)
    bars[3].set_edgecolor("#C0392B"); bars[3].set_linewidth(1.2)
    for bar in bars[4:]:
        bar.set_edgecolor("#1B5E3A"); bar.set_linewidth(1.0)

    for bar, val in zip(bars, acc):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold",
                color="#222222")

    c_val = acc[2]
    ax.axhline(c_val, color=COL_C, linestyle=":", linewidth=1.2, zorder=2, alpha=0.7)
    ax.text(0.01, c_val + 1.2, "C ceiling (pixel-only, no YOLO at all)",
            transform=ax.get_yaxis_transform(), fontsize=8, color=COL_C,
            style="italic")

    # D -> E arrows (straight, vertical space between bar tops is clear)
    for i in [4, 5]:
        ax.annotate("", xy=(i, acc[i] - 2), xytext=(i, acc[3] + 6),
                    arrowprops=dict(arrowstyle="-|>", color=COL_POS, lw=1.3,
                                    mutation_scale=12, alpha=0.75))
        delta = acc[i] - acc[3]
        ax.text(i, (acc[3] + acc[i]) / 2 + 3, f"+{delta:.1f}pp\nvs D",
                ha="center", va="center", fontsize=8.5, fontweight="bold",
                color=COL_POS,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor="none", alpha=0.75))

    ax.text(1.1, 78,
            "D vs E: p<10$^{-23}$ (McNemar)\nC vs E: n.s. (p=1.0 oracle, p=0.25 predicted)\n"
            "E-oracle vs E-predicted: n.s. (p=0.5)",
            ha="left", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0F7F2",
                      edgecolor=COL_E, alpha=0.95))

    ax.set_ylabel("Attribution Accuracy (%)")
    ax.set_ylim(0, 85)
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.set_title("Question-Type-Aware Routing Recovers the YOLO-Dilution Loss (Attribution, FT model)",
                 pad=10, fontweight="bold")
    ax.text(0.99, 0.97,
            "403 Attribution questions; deterministic judge (Qwen2.5-14B)\n"
            "Oracle = routes on ground-truth qtype (upper bound, not deployable)\n"
            "Predicted = routes on question text only (deployable)",
            transform=ax.transAxes, fontsize=8, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F5F5",
                      edgecolor="#CCCCCC", alpha=0.9))
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_router.pdf")
    fig.savefig(OUT_DIR / "fig5_router.png")
    plt.close(fig)
    print("Saved figures/fig5_router.pdf and .png")


if __name__ == "__main__":
    main()
