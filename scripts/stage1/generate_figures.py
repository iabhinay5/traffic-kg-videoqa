# -*- coding: utf-8 -*-
"""
generate_figures.py — KG-Augmented VideoQA capstone figures.

All figures use the DETERMINISTIC local-judge results (Qwen2.5-14B, greedy):
  results/sync_for_report/overall_rejudged.csv              (Qwen2.5-VL-3B + KG)
  results/sync_for_report/overall_baseline_noKG_judged.csv  (Qwen2.5-VL-3B, no KG)
  results/sync_for_report/ablation_FT_rejudged.csv          (ablation, FT backbone)
  results/sync_for_report/ablation_rejudged.csv             (ablation, ZS backbone)

Figures:
  Fig 1 — Per-category accuracy: no-KG baseline vs +KG (same model, same judge)
  Fig 2 — Ablation ladder (Attribution, FT backbone)
  Fig 3 — Per-set accuracy heatmap (+KG)
  Fig 4 — Ablation consistency: ZeroShot vs FT backbone

Usage: python scripts/stage1/generate_figures.py
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from pathlib import Path

RESULTS_DIR = Path("results/sync_for_report")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

WEIGHTS = {"BU": 1.0, "Atr": 1.2, "ER": 1.3, "RR": 1.3, "CI": 1.5}
ORDER = ["BU", "Atr", "ER", "RR", "CI"]

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.35, "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})

COL_BASE = "#9E9E9E"   # no-KG baseline (grey)
COL_OURS = "#2E8B57"   # +KG (sea green)
COL_POS  = "#2E8B57"
COL_NEG  = "#C0392B"
COL_A, COL_B, COL_C, COL_D = "#9E9E9E", "#64B5F6", "#1565C0", "#EF5350"


def per_cat_acc(df):
    g = (df.groupby("qtype")
           .agg(total=("judge_score", "count"), correct=("judge_score", "sum")))
    g["acc"] = g["correct"] / g["total"] * 100
    return {q: g.loc[q, "acc"] for q in ORDER}


def weighted_overall(acc_by_cat, counts):
    num = sum(acc_by_cat[q] * WEIGHTS[q] * counts[q] for q in ORDER)
    den = sum(WEIGHTS[q] * counts[q] for q in ORDER)
    return num / den


# ── Figure 1 — no-KG vs +KG, per category ────────────────────────────────────
def fig1_per_category():
    print("Fig 1 — per-category (no-KG vs +KG)...")
    kg = pd.read_csv(RESULTS_DIR / "overall_rejudged.csv")
    base = pd.read_csv(RESULTS_DIR / "overall_baseline_noKG_judged.csv")

    kg_acc, base_acc = per_cat_acc(kg), per_cat_acc(base)
    counts = {q: int((kg["qtype"] == q).sum()) for q in ORDER}
    kg_ov = weighted_overall(kg_acc, counts)
    base_ov = weighted_overall(base_acc, counts)

    labels = ["BU", "Attribution", "Event\nReasoning", "Reverse\nReasoning",
              "Counterfactual\nInference", "Overall\n(weighted)"]
    base_all = [base_acc[q] for q in ORDER] + [base_ov]
    ours_all = [kg_acc[q] for q in ORDER] + [kg_ov]
    deltas = [o - b for o, b in zip(ours_all, base_all)]

    x = np.arange(len(labels)); width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width/2, base_all, width, color=COL_BASE, zorder=3,
           edgecolor="white", linewidth=0.5, label="Qwen2.5-VL-3B (no KG)")
    ax.bar(x + width/2, ours_all, width, color=COL_OURS, zorder=3,
           edgecolor="white", linewidth=0.5, label="Qwen2.5-VL-3B + KG (ours)")

    for i, (d, top) in enumerate(zip(deltas, ours_all)):
        color = COL_POS if d >= 0 else COL_NEG
        prefix = "+" if d >= 0 else ""
        ax.text(x[i] + width/2, max(top, base_all[i]) + 1.5,
                f"{prefix}{d:.1f}pp", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=color)

    ax.axvline(x=len(ORDER) - 0.5, color="#AAAAAA", linewidth=1.0, linestyle=":")
    ax.set_xticks(x); ax.set_xticklabels(labels, ha="center")
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 110)
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.legend(loc="upper center", framealpha=0.9, edgecolor="#CCCCCC", ncol=2)
    ax.text(0.98, 0.96,
            "Same 3B model with/without KG\nMorning, 4 058 QA pairs\n"
            "Judge: Qwen2.5-14B (deterministic)",
            transform=ax.transAxes, fontsize=8.5, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F5F5",
                      edgecolor="#CCCCCC", alpha=0.9))
    ax.set_title("Per-Category Accuracy — Knowledge Graph Effect (same model, same judge)",
                 pad=10, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_per_category.pdf")
    fig.savefig(OUT_DIR / "fig1_per_category.png")
    plt.close(fig)


# ── Figure 2 — ablation ladder (FT) ──────────────────────────────────────────
def fig2_ablation():
    print("Fig 2 — ablation ladder...")
    df = pd.read_csv(RESULTS_DIR / "ablation_FT_rejudged.csv")
    abl = (df.groupby("condition")
             .agg(total=("judge_score", "count"), correct=("judge_score", "sum")))
    abl["acc"] = abl["correct"] / abl["total"] * 100
    order = ["A_FT", "B_ColorOnly_FT", "C_ColorRoad_FT", "D_FullKGv3"]
    labels = ["A: No KG\n(baseline)", "B: + Building\nColour",
              "C: + Road Marking\n(pixel-only)", "D: Full KG\n(+ YOLO)"]
    # Round to 1 dp BEFORE computing the incremental arrows, so the annotations
    # agree with Table 3, which tabulates differences of rounded accuracies.
    # (Unrounded, A->B is 31.0174-19.3548 = 11.66 -> "+11.7pp", which was the
    # sole inconsistency between this figure and the table.)
    acc = [round(abl.loc[c, "acc"], 1) for c in order]
    colors = [COL_A, COL_B, COL_C, COL_D]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(labels, acc, color=colors, width=0.55, edgecolor="white",
                  linewidth=0.8, zorder=3, hatch=["", "", "", "///"])
    bars[3].set_edgecolor("#C0392B"); bars[3].set_linewidth(1.2)
    for bar, val in zip(bars, acc):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.8, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold",
                color="#222222")
    for i in range(len(acc) - 1):
        delta = round(acc[i+1] - acc[i], 1)
        col_d = COL_POS if delta >= 0 else COL_NEG
        prefix = "+" if delta >= 0 else ""
        y_from, y_to = acc[i] + 2, acc[i+1] + 2
        ax.annotate("", xy=(i + 0.70, y_to), xytext=(i + 0.30, y_from),
                    arrowprops=dict(arrowstyle="-|>", color=col_d, lw=1.5,
                                    mutation_scale=14))
        ax.text((i + 0.5), max(y_from, y_to) + 2.5, f"{prefix}{delta:.1f}pp",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                color=col_d)
    ax.text(3, acc[3] - 4.5, "YOLO adds irrelevant\nobject facts -> noise",
            ha="center", va="top", fontsize=8.5, color="#C0392B", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF0EE",
                      edgecolor="#C0392B", alpha=0.9))
    ax.set_ylabel("Attribution Accuracy (%)"); ax.set_ylim(0, 90)
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.set_title("Ablation — Contribution of Each KG Component (Attribution, FT model)",
                 pad=10, fontweight="bold")
    ax.text(0.98, 0.04,
            "Controlled: all conditions share the same fine-tuned model\n"
            "403 Attribution questions; deterministic judge",
            transform=ax.transAxes, fontsize=8.5, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F5F5",
                      edgecolor="#CCCCCC", alpha=0.9))
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_ablation.pdf")
    fig.savefig(OUT_DIR / "fig2_ablation.png")
    plt.close(fig)


# ── Figure 3 — per-set heatmap (+KG) ─────────────────────────────────────────
def fig3_heatmap():
    print("Fig 3 — per-set heatmap...")
    df = pd.read_csv(RESULTS_DIR / "overall_rejudged.csv")
    piv = (df.groupby(["set", "qtype"])
             .agg(correct=("judge_score", "sum"), total=("judge_score", "count"))
             .assign(acc=lambda x: x.correct / x.total * 100)
             .reset_index().pivot(index="set", columns="qtype", values="acc"))
    piv = piv[ORDER]
    piv.index = [s.replace("Set_", "Set ") for s in piv.index]
    cmap = matplotlib.colormaps.get_cmap("RdYlGn")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    im = ax.imshow(piv.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
    ax.set_xlabel("Question Type"); ax.set_ylabel("Surveillance Set")
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            val = piv.values[i, j]
            tc = "white" if val < 35 or val > 75 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=tc)
    plt.colorbar(im, ax=ax, label="Accuracy (%)", shrink=0.85)
    ax.set_title("Per-Set Accuracy Heatmap — Qwen2.5-VL-3B + KG", pad=10,
                 fontweight="bold")
    ax.grid(False)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_heatmap.pdf")
    fig.savefig(OUT_DIR / "fig3_heatmap.png")
    plt.close(fig)


# ── Figure 4 — ZS vs FT ablation ─────────────────────────────────────────────
def fig4_ablation_comparison():
    print("Fig 4 — ablation ZS vs FT...")
    df_ft = pd.read_csv(RESULTS_DIR / "ablation_FT_rejudged.csv")
    df_zs = pd.read_csv(RESULTS_DIR / "ablation_ZS_rejudged.csv")

    def accs(df, order):
        abl = (df.groupby("condition")
                 .agg(total=("judge_score", "count"), correct=("judge_score", "sum")))
        abl["acc"] = abl["correct"] / abl["total"] * 100
        return [abl.loc[c, "acc"] for c in order]

    ft = accs(df_ft, ["A_FT", "B_ColorOnly_FT", "C_ColorRoad_FT", "D_FullKGv3"])
    zs = accs(df_zs, ["A_ZeroShot", "B_ColorOnly", "C_ColorRoad", "D_FullKGv3"])
    labels = ["No KG", "+ Bldg Colour", "+ Road Marking", "+ YOLO"]
    x = np.arange(len(labels)); width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width/2, zs, width, color="#78909C", label="Zero-shot backbone",
           zorder=3, edgecolor="white")
    ax.bar(x + width/2, ft, width, color="#1565C0", label="Fine-tuned backbone",
           zorder=3, edgecolor="white")
    for i, (vz, vf) in enumerate(zip(zs, ft)):
        ax.text(x[i] - width/2, vz + 0.8, f"{vz:.1f}", ha="center", va="bottom",
                fontsize=8.5, color="#444444")
        ax.text(x[i] + width/2, vf + 0.8, f"{vf:.1f}", ha="center", va="bottom",
                fontsize=8.5, color="#1565C0", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Attribution Accuracy (%)"); ax.set_ylim(0, 80)
    ax.legend(framealpha=0.9, edgecolor="#CCCCCC", fontsize=9)
    ax.set_title("Ablation Consistency — Zero-Shot vs Fine-Tuned Backbone",
                 pad=10, fontweight="bold")
    ax.text(0.98, 0.96,
            "C > D holds in both backbones\n-> YOLO noise is backbone-agnostic",
            transform=ax.transAxes, fontsize=8.5, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F5F5",
                      edgecolor="#CCCCCC", alpha=0.9))
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_ablation_comparison.pdf")
    fig.savefig(OUT_DIR / "fig4_ablation_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_per_category()
    fig2_ablation()
    fig3_heatmap()
    fig4_ablation_comparison()
    print("\nAll figures saved to figures/")
