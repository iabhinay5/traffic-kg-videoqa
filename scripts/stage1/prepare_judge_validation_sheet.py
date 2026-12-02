"""
prepare_judge_validation_sheet.py — item 4 (judge validation), sheet prep half.

Samples ~200 predictions stratified across question type (BU/Atr/ER/RR/CI) x
condition (no-KG / +KG), balanced where possible between judge_score=1 and
judge_score=0 within each stratum (so the human-labeled sample isn't
dominated by whichever class is easy in that stratum, e.g. BU is ~96%
"correct" so a plain random sample would barely test the judge's ability to
catch wrong answers).

Produces two files in results/judge_validation/ (a new directory — does not
touch results/sync_for_report):

  labeling_sheet.csv   — BLIND: question, generated_answer, actual_answer,
                          and an empty human_label column. NO judge_score
                          column, and row order is shuffled (not grouped by
                          stratum) — the annotator labels this without seeing
                          what the judge said, so the agreement check is honest.
  answer_key.csv        — sample_id -> judge_score + stratum info, used only
                          by compute_judge_agreement.py after the sheet comes
                          back filled in. Keep this file closed while labeling.

Labeling instructions (same rubric the deterministic LENIENT judge was given
— see JUDGE_SYSTEM_LENIENT in scripts/stage1/local_judge_rejudge.py) are written to
results/judge_validation/LABELING_INSTRUCTIONS.txt.

Usage:
    python scripts/stage1/prepare_judge_validation_sheet.py [--n_per_cell 20] [--seed 0]
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "sync_for_report"
OUT_DIR = Path(__file__).resolve().parents[2] / "results" / "judge_validation"

SOURCES = {
    "no-KG": "overall_baseline_noKG_judged.csv",
    "+KG":   "overall_rejudged.csv",
}

INSTRUCTIONS = """\
JUDGE VALIDATION — LABELING INSTRUCTIONS
=========================================

You are checking agreement with the deterministic local judge
(Qwen2.5-14B-Instruct, LENIENT prompt) used for every number in the paper.

For each row in labeling_sheet.csv, read the Question, the model's Generated
Answer, and the Ground-Truth Answer. Fill in the `human_label` column with
1 or 0 using EXACTLY the same rubric the judge was given:

    "Judge whether a predicted answer is semantically correct given the
    ground-truth answer. Consider paraphrases, synonyms, and partial
    matches as correct. Respond 1 if correct, 0 if incorrect."

Notes:
  - This is deliberately the LENIENT rubric (matches the paper's primary
    reported numbers). Don't apply your own stricter standard — the point
    is to measure agreement with THIS rubric, not to re-decide what
    "correct" should mean.
  - Judge every row independently; don't go back and revise earlier rows
    based on later ones.
  - You will not see the judge's own verdict while labeling (labeling_sheet.csv
    has no judge_score column, and rows are shuffled, not grouped) — this is
    intentional, to keep the agreement check honest.
  - Leave human_label BLANK if you genuinely cannot tell from the text alone
    (e.g. the question needs the video) — don't guess. Blank rows are
    dropped from the kappa computation, not counted as errors.

When done, save the file (same filename, same columns) and hand it back.
Then run: python scripts/stage1/compute_judge_agreement.py
"""


def load(path):
    return list(csv.DictReader(open(RESULTS_DIR / path, encoding="utf-8")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_cell", type=int, default=20,
                     help="Samples per (qtype, condition) cell. 5 qtypes x 2 conditions x "
                          "n_per_cell = total sheet size (default 20 -> 200 total).")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sampled = []
    for cond, fname in SOURCES.items():
        rows = load(fname)
        by_qt_score = defaultdict(list)
        for r in rows:
            by_qt_score[(r["qtype"], r.get("judge_score", "0"))].append(r)

        for qt in ["BU", "Atr", "ER", "RR", "CI"]:
            pool1 = by_qt_score[(qt, "1")]
            pool0 = by_qt_score[(qt, "0")]
            random.shuffle(pool1)
            random.shuffle(pool0)
            half = args.n_per_cell // 2
            take1 = pool1[:half]
            take0 = pool0[:half]
            # top up from whichever pool has more, if one class is short
            shortfall = args.n_per_cell - len(take1) - len(take0)
            if shortfall > 0:
                leftover = pool1[half:] + pool0[half:]
                random.shuffle(leftover)
                take1_take0 = take1 + take0
                extra = leftover[:shortfall]
                for r in extra:
                    (take1 if r.get("judge_score") == "1" else take0).append(r)
            for r in take1 + take0:
                sampled.append({
                    "condition": cond,
                    "qtype": r["qtype"],
                    "question_id": r["question_id"],
                    "question": r["question"],
                    "generated_answer": r.get("generated_answer", ""),
                    "actual_answer": r.get("actual_answer", ""),
                    "judge_score": r.get("judge_score", ""),
                })

    random.shuffle(sampled)
    for i, r in enumerate(sampled):
        r["sample_id"] = f"S{i:04d}"

    # ── Blind labeling sheet ─────────────────────────────────────────────────
    sheet_path = OUT_DIR / "labeling_sheet.csv"
    with open(sheet_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "sample_id", "question", "generated_answer", "actual_answer", "human_label",
        ])
        w.writeheader()
        for r in sampled:
            w.writerow({
                "sample_id": r["sample_id"],
                "question": r["question"],
                "generated_answer": r["generated_answer"],
                "actual_answer": r["actual_answer"],
                "human_label": "",
            })

    # ── Hidden answer key ────────────────────────────────────────────────────
    key_path = OUT_DIR / "answer_key.csv"
    with open(key_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "sample_id", "condition", "qtype", "question_id", "judge_score",
        ])
        w.writeheader()
        for r in sampled:
            w.writerow({k: r[k] for k in ["sample_id", "condition", "qtype", "question_id", "judge_score"]})

    (OUT_DIR / "LABELING_INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")

    print(f"Sheet size: {len(sampled)} rows")
    by_cell = defaultdict(int)
    for r in sampled:
        by_cell[(r["qtype"], r["condition"])] += 1
    for qt in ["BU", "Atr", "ER", "RR", "CI"]:
        print(f"  {qt:5s} no-KG={by_cell[(qt,'no-KG')]:3d}  +KG={by_cell[(qt,'+KG')]:3d}")
    print(f"\nWrote:\n  {sheet_path}  (blind — hand this to the annotator)\n  {key_path}  (keep closed until labeling is done)\n  {OUT_DIR / 'LABELING_INSTRUCTIONS.txt'}")


if __name__ == "__main__":
    main()
