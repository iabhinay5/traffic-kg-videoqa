"""
rv40 — blind, stratified sample for HUMAN validation of the answer judges (two annotators).

Draws N_PER_CELL items per (question type x condition) from the generated answers, de-duplicates
identical (question, ground truth, prediction) triples, shuffles, gives the first --overlap items to
every annotator (agreement) and deals the rest out in turn, and writes:
  results/revision/human_validation/items.json          what the annotators see (no condition, no scores)
  results/revision/human_validation/key.csv             sample_id -> condition / question_id / set (kept by you)
  results/revision/human_validation/label_<name>.html   one self-contained labelling page per annotator

Annotators see only question, ground-truth answer and prediction (same information as the judges),
mark Correct / Incorrect / Can't tell, and may flag a ground truth that itself looks wrong.
The page autosaves in the browser and exports labels_<name>.csv.

  python scripts/stage2/rv40_make_validation_sample.py --annotators Abhinay Anwar
  python scripts/stage2/rv40_make_validation_sample.py --conditions none stsg v1_flat --per_cell 27 --overlap 100
"""

import argparse
import csv
import json
import random
from pathlib import Path

import pandas as pd

import rv_common as R

RUBRIC = ("Mark CORRECT if the prediction gives the same answer as the ground truth: paraphrases, "
          "synonyms and extra correct detail are fine. Mark INCORRECT if it gives a different answer, "
          "a contradictory yes/no, a different attribute or value, or does not answer. Use CAN'T TELL "
          "only if the ground truth itself is too ambiguous to decide. Judge each item on its own.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--backbone", default="qwen3b_ft")
    ap.add_argument("--conditions", nargs="+", default=["none", "stsg", "v1_flat"])
    ap.add_argument("--questions_stem", default="overall_judged")
    ap.add_argument("--per_cell", type=int, default=27, help="items per (qtype x condition); 27 x 5 x 3 = 405")
    ap.add_argument("--annotators", nargs="+", default=["A1", "A2"])
    ap.add_argument("--overlap", type=int, default=100, help="items labelled by every annotator (agreement)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    od = R.out_dir(B, "human_validation")
    if (od / "key.csv").exists():
        raise SystemExit(f"{od/'key.csv'} exists — the sample is frozen once drawn. Delete it only on purpose.")

    rng = random.Random(args.seed)
    picked, seen = [], set()
    for cond in args.conditions:
        f = B / "results" / "revision" / "runs" / args.backbone / f"{cond}__{args.questions_stem}.csv"
        df = pd.read_csv(f).fillna("")
        df = df[~df.generated_answer.str.startswith("ERROR")]
        for qt, g in df.groupby("qtype"):
            rows = g.to_dict("records")
            rng.shuffle(rows)
            n = 0
            for r in rows:
                sig = (r["question"].strip().lower(), str(r["actual_answer"]).strip().lower(),
                       str(r["generated_answer"]).strip().lower())
                if sig in seen:
                    continue
                seen.add(sig)
                picked.append({**r, "condition": cond})
                n += 1
                if n >= args.per_cell:
                    break
    rng.shuffle(picked)
    names = list(args.annotators)
    items, owners = [], {}
    with open(od / "key.csv", "w", newline="", encoding="utf-8") as fk:
        w = csv.writer(fk)
        w.writerow(["sample_id", "condition", "backbone", "question_id", "set", "qtype", "assigned_to"])
        for i, r in enumerate(picked):
            sid = f"H{i:04d}"
            # first `overlap` items (random order) to everyone for agreement, the rest dealt out in turn
            owners[sid] = names if i < args.overlap else [names[(i - args.overlap) % len(names)]]
            w.writerow([sid, r["condition"], args.backbone, r["question_id"], r["set"], r["qtype"],
                        "+".join(owners[sid])])
            items.append({"id": sid, "q": r["question"], "gt": str(r["actual_answer"]),
                          "pred": str(r["generated_answer"])})
    json.dump(items, open(od / "items.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)

    tpl = (Path(__file__).resolve().parent / "templates" / "label_answers.html").read_text(encoding="utf-8")
    for name in names:
        mine = [it for it in items if name in owners[it["id"]]]
        page = (tpl.replace("__ITEMS__", json.dumps(mine, ensure_ascii=False).replace("</", "<\\/"))
                   .replace("__ANNOTATOR__", name).replace("__RUBRIC__", RUBRIC)
                   .replace("__SAMPLE_ID__", f"udvqa-hv-{args.seed}-{len(items)}-{name}"))
        (od / f"label_{name}.html").write_text(page, encoding="utf-8")
        print(f"  label_{name}.html: {len(mine)} items")
    print(f"{len(items)} items ({min(args.overlap, len(items))} shared) "
          f"({pd.Series([r['qtype'] for r in picked]).value_counts().to_dict()}) -> {od}")
    print("Send each annotator their label_<name>.html. They return labels_<name>.csv.")


if __name__ == "__main__":
    main()
