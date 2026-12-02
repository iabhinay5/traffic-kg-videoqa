"""
stats_router.py — significance testing for the router result (403-question
Attribution ablation subset). Companion to stats_analysis.py, which covers
the original A/B/C/D ablation; this covers the new router conditions E.

Usage:
    python scripts/stage1/stats_router.py
"""

import csv
import math
from collections import defaultdict
from pathlib import Path
from scipy.stats import binomtest

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "ablation"
Z_95 = 1.959963984540054


def wilson_ci(correct, total, z=Z_95):
    if total == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = correct / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half = (z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(n10, n01):
    n = n10 + n01
    if n == 0:
        return float("nan")
    k = min(n10, n01)
    return binomtest(k, n, 0.5, alternative="two-sided").pvalue


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    by_cond = defaultdict(dict)
    for r in rows:
        by_cond[r["condition"]][r["question_id"]] = int(float(r["judge_score"]))
    return by_cond


def sig(p):
    return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))


def mcnemar_pair(scores_a, scores_b, label):
    ids = sorted(set(scores_a) & set(scores_b))
    n10 = sum(1 for i in ids if scores_a[i] == 1 and scores_b[i] == 0)
    n01 = sum(1 for i in ids if scores_a[i] == 0 and scores_b[i] == 1)
    p = exact_mcnemar(n10, n01)
    print(f"  {label:32s} n={len(ids):3d}  n10={n10:3d} n01={n01:3d}  p={p:.3e}  {sig(p)}")


def main():
    oracle = load(RESULTS_DIR / "ablation_FT_router-oracle_rejudged.csv")
    pred = load(RESULTS_DIR / "ablation_FT_router-predicted_rejudged.csv")

    print("=" * 78)
    print("PART 1 — Wilson 95% CI per condition")
    print("=" * 78)
    conds = [
        ("A (no KG)", oracle["A_FT"]),
        ("B (+colour)", oracle["B_ColorOnly_FT"]),
        ("C (+road)", oracle["C_ColorRoad_FT"]),
        ("D (+YOLO, no router)", oracle["D_FullKGv3"]),
        ("E (+YOLO, oracle router)", oracle["E_RouterOracle_FT"]),
        ("E (+YOLO, predicted router)", pred["E_RouterPredicted_FT"]),
    ]
    for label, scores in conds:
        c, t = sum(scores.values()), len(scores)
        p, lo, hi = wilson_ci(c, t)
        print(f"  {label:30s} {c:3d}/{t:3d} = {100*p:5.1f}%   95% CI [{100*lo:5.1f}%, {100*hi:5.1f}%]")

    print()
    print("=" * 78)
    print("PART 2 — Exact McNemar (paired, same 403 questions)")
    print("=" * 78)
    print("Does the router recover the YOLO-dilution loss? (D vs E)")
    mcnemar_pair(oracle["D_FullKGv3"], oracle["E_RouterOracle_FT"], "D vs E-oracle")
    mcnemar_pair(pred["D_FullKGv3"], pred["E_RouterPredicted_FT"], "D vs E-predicted")
    print()
    print("Does the router (with YOLO in the graph) match the no-YOLO ceiling C?")
    mcnemar_pair(oracle["C_ColorRoad_FT"], oracle["E_RouterOracle_FT"], "C vs E-oracle")
    mcnemar_pair(pred["C_ColorRoad_FT"], pred["E_RouterPredicted_FT"], "C vs E-predicted")
    print()
    print("Is the oracle-vs-predicted gap itself significant? (upper bound vs deployable)")
    mcnemar_pair(oracle["E_RouterOracle_FT"], pred["E_RouterPredicted_FT"], "E-oracle vs E-predicted")

    print()
    print("=" * 78)
    print("PART 3 — Sanity: A/B/C/D identical across both files (they should be —")
    print("same fixed source data regardless of --with_router)")
    print("=" * 78)
    for cond in ["A_FT", "B_ColorOnly_FT", "C_ColorRoad_FT", "D_FullKGv3"]:
        mismatches = sum(1 for qid in oracle[cond] if oracle[cond].get(qid) != pred[cond].get(qid))
        print(f"  {cond:20s} mismatches between oracle-file and predicted-file copies: {mismatches}")


if __name__ == "__main__":
    main()
