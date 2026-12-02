"""
stats_analysis.py — significance testing for the CODS submission (item 3).

Runs entirely on existing results/sync_for_report/*.csv. No GPU, no judge
calls — pure post-hoc analysis of already-judged predictions.

1. Exact McNemar test (paired, binomial-exact — valid at any n, not just the
   chi-square-approximation regime) on with-KG vs without-KG outcomes, for
   Attribution, Event Reasoning, and overall (4,058 paired questions,
   overall_baseline_noKG_judged.csv vs overall_rejudged.csv).

2. Wilson score interval (95%) on every cell of:
     - the main results table (no-KG / +KG, per category + overall)
     - the ablation ladder (A / B / C / D, 403-question Attribution subset)

Usage:
    python scripts/stage1/stats_analysis.py
"""

import csv
import math
from collections import defaultdict
from pathlib import Path
from scipy.stats import binomtest

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "sync_for_report"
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
    """n10 = condition1 correct & condition2 wrong; n01 = reverse.
    Two-sided exact binomial test on the discordant pairs."""
    n = n10 + n01
    if n == 0:
        return float("nan"), n10, n01
    k = min(n10, n01)
    p = binomtest(k, n, 0.5, alternative="two-sided").pvalue
    return p, n10, n01


def load(path):
    return list(csv.DictReader(open(RESULTS_DIR / path, encoding="utf-8")))


def score(row):
    try:
        return int(float(row.get("judge_score", 0)))
    except (TypeError, ValueError):
        return 0


def print_header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main():
    # ── Part 1: McNemar on the clean same-judge, same-backbone overall pair ──
    print_header("PART 1 — Exact McNemar test: no-KG vs +KG (paired, same 4,058 questions)")

    no_kg = {r["question_id"]: r for r in load("overall_baseline_noKG_judged.csv")}
    kg = {r["question_id"]: r for r in load("overall_rejudged.csv")}
    common = sorted(set(no_kg) & set(kg))
    assert len(common) == 4058, f"expected 4058 paired questions, got {len(common)}"

    def mcnemar_for(qtype_filter=None, label="overall"):
        n10 = n01 = 0  # n10: no-KG correct, +KG wrong | n01: no-KG wrong, +KG correct
        for qid in common:
            r0, r1 = no_kg[qid], kg[qid]
            if qtype_filter and r0.get("qtype") != qtype_filter:
                continue
            s0, s1 = score(r0), score(r1)
            if s0 == 1 and s1 == 0:
                n10 += 1
            elif s0 == 0 and s1 == 1:
                n01 += 1
        p, _, _ = exact_mcnemar(n10, n01)
        print(f"  {label:10s}  no-KG-only-correct(n10)={n10:4d}  "
              f"+KG-only-correct(n01)={n01:4d}  discordant n={n10+n01:4d}  "
              f"p={p:.3e}  {'***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.'))}")
        return p, n10, n01

    mcnemar_for("Atr", "Attribution")
    mcnemar_for("ER", "EventReason")
    mcnemar_for(None, "Overall")

    # ── Part 2: Wilson CIs on the main results table ────────────────────────
    print_header("PART 2 — Wilson 95% CI: main results table (no-KG vs +KG)")
    for name, rows in [("no-KG (baseline)", no_kg.values()), ("+KG (full v3)", kg.values())]:
        print(f"\n  {name}:")
        by_qt = defaultdict(lambda: [0, 0])
        for r in rows:
            by_qt[r["qtype"]][1] += 1
            by_qt[r["qtype"]][0] += score(r)
        tot_c = tot_t = 0
        for qt in ["BU", "Atr", "ER", "RR", "CI"]:
            c, t = by_qt[qt]
            tot_c += c; tot_t += t
            p, lo, hi = wilson_ci(c, t)
            print(f"    {qt:5s} {c:4d}/{t:4d} = {100*p:5.1f}%   95% CI [{100*lo:5.1f}%, {100*hi:5.1f}%]")
        p, lo, hi = wilson_ci(tot_c, tot_t)
        print(f"    {'ALL':5s} {tot_c:4d}/{tot_t:4d} = {100*p:5.1f}%   95% CI [{100*lo:5.1f}%, {100*hi:5.1f}%]")

    # ── Part 3: Wilson CIs on the ablation ladder ───────────────────────────
    print_header("PART 3 — Wilson 95% CI: ablation ladder (403-Q Attribution subset, FT backbone)")
    abl = load("ablation_FT_rejudged.csv")
    by_cond = defaultdict(lambda: [0, 0])
    for r in abl:
        by_cond[r["condition"]][1] += 1
        by_cond[r["condition"]][0] += score(r)
    order = ["A_FT", "B_ColorOnly_FT", "C_ColorRoad_FT", "D_FullKGv3"]
    labels = {"A_FT": "A (no KG)", "B_ColorOnly_FT": "B (+colour)",
              "C_ColorRoad_FT": "C (+road)", "D_FullKGv3": "D (+YOLO)"}
    for cid in order:
        c, t = by_cond[cid]
        p, lo, hi = wilson_ci(c, t)
        print(f"  {labels[cid]:14s} {c:3d}/{t:3d} = {100*p:5.1f}%   95% CI [{100*lo:5.1f}%, {100*hi:5.1f}%]")

    # ── Part 4: McNemar on the ablation ladder's key adjacent-step claims ──
    print_header("PART 4 — Exact McNemar: ablation adjacent-step comparisons (403-Q, paired)")
    by_cond_rows = defaultdict(dict)
    for r in abl:
        by_cond_rows[r["condition"]][r["question_id"]] = r
    steps = [("A_FT", "B_ColorOnly_FT", "A -> B  (+colour)"),
             ("B_ColorOnly_FT", "C_ColorRoad_FT", "B -> C  (+road)"),
             ("C_ColorRoad_FT", "D_FullKGv3", "C -> D  (+YOLO, the central claim)")]
    for c1, c2, label in steps:
        ids = sorted(set(by_cond_rows[c1]) & set(by_cond_rows[c2]))
        n10 = n01 = 0
        for qid in ids:
            s1, s2 = score(by_cond_rows[c1][qid]), score(by_cond_rows[c2][qid])
            if s1 == 1 and s2 == 0: n10 += 1
            elif s1 == 0 and s2 == 1: n01 += 1
        p, _, _ = exact_mcnemar(n10, n01)
        sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.'))
        print(f"  {label:38s} n={len(ids):3d}  n10={n10:3d} n01={n01:3d}  p={p:.3e}  {sig}")


if __name__ == "__main__":
    main()
