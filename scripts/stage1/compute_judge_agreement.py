"""
compute_judge_agreement.py — item 4 (judge validation), scoring half.

Run AFTER results/judge_validation/labeling_sheet.csv has been filled in
(human_label column populated with 0/1, blanks left for "can't tell").
Joins against the hidden answer_key.csv and reports:
  - overall Cohen's kappa (judge vs human)
  - per-qtype kappa
  - per-condition (no-KG / +KG) kappa
  - simple agreement rate + confusion counts
  - a few disagreement examples printed for spot-checking

Usage:
    python scripts/stage1/compute_judge_agreement.py
"""

import csv
from collections import defaultdict
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[2] / "results" / "judge_validation"


def cohens_kappa(pairs):
    """pairs: list of (judge_label, human_label), both 0/1 ints."""
    n = len(pairs)
    if n == 0:
        return float("nan"), 0
    po = sum(1 for j, h in pairs if j == h) / n
    p_judge_1 = sum(1 for j, _ in pairs if j == 1) / n
    p_human_1 = sum(1 for _, h in pairs if h == 1) / n
    pe = p_judge_1 * p_human_1 + (1 - p_judge_1) * (1 - p_human_1)
    if pe == 1:
        return 1.0, n  # degenerate, perfect chance agreement
    kappa = (po - pe) / (1 - pe)
    return kappa, n


def main():
    sheet_path = OUT_DIR / "labeling_sheet.csv"
    key_path = OUT_DIR / "answer_key.csv"
    if not sheet_path.exists() or not key_path.exists():
        raise SystemExit(f"Missing {sheet_path} or {key_path} — run "
                          f"prepare_judge_validation_sheet.py first.")

    sheet = {r["sample_id"]: r for r in csv.DictReader(open(sheet_path, encoding="utf-8"))}
    key = {r["sample_id"]: r for r in csv.DictReader(open(key_path, encoding="utf-8"))}

    missing_ids = set(key) - set(sheet)
    if missing_ids:
        raise SystemExit(f"{len(missing_ids)} sample_ids in answer_key.csv are missing from "
                          f"labeling_sheet.csv — did the sheet get edited/reordered by mistake?")

    joined = []
    n_blank = 0
    n_bad = 0
    for sid, k in key.items():
        s = sheet.get(sid)
        if s is None:
            continue
        h = (s.get("human_label") or "").strip()
        if h == "":
            n_blank += 1
            continue
        if h not in ("0", "1"):
            n_bad += 1
            continue
        j = k["judge_score"].strip()
        if j not in ("0", "1"):
            continue
        joined.append({
            "sample_id": sid,
            "qtype": k["qtype"],
            "condition": k["condition"],
            "judge": int(j),
            "human": int(h),
            "question_id": k["question_id"],
        })

    print(f"Labeled rows usable: {len(joined)} / {len(key)}  "
          f"(blank: {n_blank}, unparseable: {n_bad})")
    if len(joined) < 30:
        print("WARNING: fewer than 30 usable labels — kappa will be noisy. "
              "Consider labeling more rows before reporting this in the paper.")

    pairs = [(r["judge"], r["human"]) for r in joined]
    kappa, n = cohens_kappa(pairs)
    agree = sum(1 for j, h in pairs if j == h) / n if n else float("nan")
    print(f"\nOVERALL: Cohen's kappa = {kappa:.3f}   raw agreement = {100*agree:.1f}%   n={n}")

    # confusion counts
    tp = sum(1 for j, h in pairs if j == 1 and h == 1)
    fp = sum(1 for j, h in pairs if j == 1 and h == 0)  # judge said correct, human says wrong
    fn = sum(1 for j, h in pairs if j == 0 and h == 1)  # judge said wrong, human says correct
    tn = sum(1 for j, h in pairs if j == 0 and h == 0)
    print(f"  judge=1,human=1: {tp}   judge=1,human=0 (judge too lenient): {fp}")
    print(f"  judge=0,human=1 (judge too strict):  {fn}   judge=0,human=0: {tn}")

    print("\nBy qtype:")
    by_qt = defaultdict(list)
    for r in joined:
        by_qt[r["qtype"]].append((r["judge"], r["human"]))
    for qt in ["BU", "Atr", "ER", "RR", "CI"]:
        k, n = cohens_kappa(by_qt.get(qt, []))
        print(f"  {qt:5s} kappa={k:.3f}  n={n}")

    print("\nBy condition:")
    by_cond = defaultdict(list)
    for r in joined:
        by_cond[r["condition"]].append((r["judge"], r["human"]))
    for cond in ["no-KG", "+KG"]:
        k, n = cohens_kappa(by_cond.get(cond, []))
        print(f"  {cond:6s} kappa={k:.3f}  n={n}")

    disagreements = [r for r in joined if r["judge"] != r["human"]]
    print(f"\n{len(disagreements)} disagreements. First 10 (question_id, qtype, condition, judge, human):")
    for r in disagreements[:10]:
        print(f"  {r['question_id']:>10}  {r['qtype']:5s}  {r['condition']:6s}  "
              f"judge={r['judge']} human={r['human']}")


if __name__ == "__main__":
    main()
