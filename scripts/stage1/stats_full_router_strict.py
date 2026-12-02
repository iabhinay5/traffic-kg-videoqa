"""
stats_full_router_strict.py — strict-judge companion to stats_full_router.py.
Same four-way comparison, under the strict judge prompt, to confirm the
router's effects hold under a harsher rubric, not just the lenient/primary one.

  baseline  = results/sync_for_report/overall_baseline_noKG_judged_strict.csv
  original  = results/sync_for_report/overall_rejudged_strict.csv
  oracle    = results/router_experiment/overall_kg_route-oracle_strict_rejudged.csv
  predicted = results/router_experiment/overall_kg_route-predicted_strict_rejudged.csv
"""

import csv
import math
from collections import defaultdict
from pathlib import Path
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
SYNC = ROOT / "results" / "sync_for_report"
ROUTER = ROOT / "results" / "router_experiment"
Z_95 = 1.959963984540054
ORDER = ["BU", "Atr", "ER", "RR", "CI"]
WEIGHTS = {"BU": 1.0, "Atr": 1.2, "ER": 1.3, "RR": 1.3, "CI": 1.5}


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
    return binomtest(min(n10, n01), n, 0.5, alternative="two-sided").pvalue


def sig(p):
    if p != p:
        return "n/a"
    return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))


def load(path):
    return {r["question_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def score(row):
    return int(float(row.get("judge_score", 0)))


def per_category(by_qid):
    tot, cor = defaultdict(int), defaultdict(int)
    for r in by_qid.values():
        tot[r["qtype"]] += 1
        cor[r["qtype"]] += score(r)
    return tot, cor


def weighted_overall(tot, cor):
    num = sum(WEIGHTS[q] * cor[q] for q in ORDER)
    den = sum(WEIGHTS[q] * tot[q] for q in ORDER)
    return num / den


def mcnemar_pair(a, b, common_ids, qtype_filter, label):
    n10 = n01 = 0
    for qid in common_ids:
        ra, rb = a[qid], b[qid]
        if qtype_filter and ra["qtype"] != qtype_filter:
            continue
        sa, sb = score(ra), score(rb)
        if sa == 1 and sb == 0:
            n10 += 1
        elif sa == 0 and sb == 1:
            n01 += 1
    p = exact_mcnemar(n10, n01)
    print(f"  {label:34s} n10={n10:4d} n01={n01:4d}  p={p:.3e}  {sig(p)}")


def main():
    baseline = load(SYNC / "overall_baseline_noKG_judged_strict.csv")
    original = load(SYNC / "overall_rejudged_strict.csv")
    oracle = load(ROUTER / "overall_kg_route-oracle_strict_rejudged.csv")
    predicted = load(ROUTER / "overall_kg_route-predicted_strict_rejudged.csv")

    common_ids = set(baseline) & set(original) & set(oracle) & set(predicted)
    print(f"Common question_ids across all 4 STRICT files: {len(common_ids)} (expect 4058)\n")

    print("=" * 90)
    print("PART 1 (STRICT) — Wilson 95% CI per category, all four conditions")
    print("=" * 90)
    for label, by_qid in [("baseline (no-KG)", baseline), ("un-routed system D", original),
                          ("NEW oracle router", oracle), ("NEW predicted router", predicted)]:
        tot, cor = per_category(by_qid)
        print(f"\n  {label}:")
        for qt in ORDER:
            p, lo, hi = wilson_ci(cor[qt], tot[qt])
            print(f"    {qt:5s} {cor[qt]:4d}/{tot[qt]:4d} = {100*p:5.1f}%   95% CI [{100*lo:5.1f}%, {100*hi:5.1f}%]")
        w = weighted_overall(tot, cor)
        tc, tt = sum(cor[q] for q in ORDER), sum(tot[q] for q in ORDER)
        p, lo, hi = wilson_ci(tc, tt)
        print(f"    {'ALL(unwt)':10s} {tc:4d}/{tt:4d} = {100*p:5.1f}%   95% CI [{100*lo:5.1f}%, {100*hi:5.1f}%]")
        print(f"    {'weighted':10s} {100*w:5.2f}%")

    print("\n" + "=" * 90)
    print("PART 2 (STRICT) — McNemar: router vs baseline")
    print("=" * 90)
    for label, by_qid in [("oracle", oracle), ("predicted", predicted)]:
        print(f"\n  baseline vs {label}:")
        mcnemar_pair(baseline, by_qid, common_ids, None, "overall")
        mcnemar_pair(baseline, by_qid, common_ids, "Atr", "Attribution")
        mcnemar_pair(baseline, by_qid, common_ids, "ER", "Event Reasoning")

    print("\n" + "=" * 90)
    print("PART 3 (STRICT) — McNemar: router vs un-routed system D")
    print("=" * 90)
    for label, by_qid in [("oracle", oracle), ("predicted", predicted)]:
        print(f"\n  un-routed D vs {label}:")
        mcnemar_pair(original, by_qid, common_ids, None, "overall")
        mcnemar_pair(original, by_qid, common_ids, "Atr", "Attribution")
        mcnemar_pair(original, by_qid, common_ids, "ER", "Event Reasoning")

    print("\n" + "=" * 90)
    print("PART 4 (STRICT) — McNemar: oracle vs predicted")
    print("=" * 90)
    mcnemar_pair(oracle, predicted, common_ids, None, "overall")
    mcnemar_pair(oracle, predicted, common_ids, "Atr", "Attribution")


if __name__ == "__main__":
    main()
