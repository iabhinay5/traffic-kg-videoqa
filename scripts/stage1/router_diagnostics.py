"""
router_diagnostics.py — validates src/kg/kg_prompt.py against existing data.

Two things, both local / no GPU:

1. Quantifies the substring-matching bug fix: how often the OLD (substring)
   traffic_light trigger fired vs. the NEW (word-boundary) one, on the real
   question text in results/sync_for_report/overall_rejudged.csv.

2. Validates the predicted_route() classifier against the oracle qtype label
   on the same file: precision/recall for ER and Atr detection, plus the
   full confusion matrix. This is the number that belongs in the paper's
   oracle-vs-predicted routing table.

Usage:
    python scripts/stage1/router_diagnostics.py [path/to/overall_rejudged.csv]
"""

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "kg"))
from kg_prompt import predicted_route, oracle_route, CATEGORY_TRIGGERS  # noqa: E402

DEFAULT_CSV = Path(__file__).resolve().parents[2] / "results" / "sync_for_report" / "overall_rejudged.csv"


def old_substring_signal_hit(q_lower):
    return any(w in q_lower for w in CATEGORY_TRIGGERS["traffic_light"])


def new_wordboundary_signal_hit(q_lower):
    return any(re.search(r"\b" + re.escape(w) + r"\b", q_lower)
               for w in CATEGORY_TRIGGERS["traffic_light"])


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    print(f"Loaded {len(rows)} rows from {path}\n")

    # ── Part 1: bug-fix impact ──────────────────────────────────────────────
    by_qt_old = Counter()
    by_qt_new = Counter()
    by_qt_total = Counter()
    for r in rows:
        ql = r["question"].lower()
        qt = r["qtype"]
        by_qt_total[qt] += 1
        if old_substring_signal_hit(ql):
            by_qt_old[qt] += 1
        if new_wordboundary_signal_hit(ql):
            by_qt_new[qt] += 1

    print("=== traffic_light trigger fire-rate: substring (buggy) vs word-boundary (fixed) ===")
    for qt in sorted(by_qt_total):
        t = by_qt_total[qt]
        print(f"  {qt:5s}  old={by_qt_old[qt]:4d}/{t} ({100*by_qt_old[qt]/t:5.1f}%)   "
              f"new={by_qt_new[qt]:4d}/{t} ({100*by_qt_new[qt]/t:5.1f}%)")
    print()

    # ── Part 2: predicted_route() vs oracle qtype ───────────────────────────
    confusion = defaultdict(Counter)
    for r in rows:
        qt = r["qtype"]
        pred = predicted_route(r["question"])
        confusion[qt][pred or "OTHER"] += 1

    def prf(target):
        tp = fp = fn = 0
        for qt, preds in confusion.items():
            for pred, n in preds.items():
                if pred == target:
                    tp += n if qt == target else 0
                    fp += n if qt != target else 0
            fn += sum(n for pred, n in preds.items() if pred != target) if qt == target else 0
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        return prec, rec, tp, fp, fn

    print("=== predicted_route() vs oracle qtype — confusion matrix ===")
    for qt in ["BU", "Atr", "ER", "RR", "CI"]:
        print(f"  {qt:5s} {dict(confusion.get(qt, {}))}")
    print()
    for target in ["ER", "Atr"]:
        prec, rec, tp, fp, fn = prf(target)
        print(f"{target} detector: precision={prec:.3f} recall={rec:.3f} "
              f"(tp={tp} fp={fp} fn={fn})")

    # ── Part 3: oracle_route sanity ─────────────────────────────────────────
    print()
    print("=== oracle_route() sanity (should be identity for Atr/ER, None otherwise) ===")
    for qt in ["BU", "Atr", "ER", "RR", "CI"]:
        print(f"  oracle_route({qt!r}) = {oracle_route(qt)!r}")


if __name__ == "__main__":
    main()
