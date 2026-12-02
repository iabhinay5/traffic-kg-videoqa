"""
rv01 — train the learned question-type router (an ABLATION in the revision; the main
method uses no router) and score it on held-out data. CPU only, question text only.

Train: the router_pool camera sets (rv_common.SPLITS) — late-morning and unknown-time sets
that are never evaluated on. Scored on: dev (Set_11), the morning test set (the old paper's
4,058 questions), and the held-out afternoon and evening sets. No test or held-out set is
ever seen during training or C selection (grouped CV on the pool, grouped by clip).

  python scripts/stage2/rv01_train_router.py

Outputs (results/revision/router/):
  router.joblib            the frozen router used by the stsg_router ablation
  router_eval.json         CV choice, per-split P/R/F1 + confusion, wording-overlap report,
                           and the v1 regex router scored on the same splits for comparison
  test_predictions.csv     question_id, set, qtype, predicted (morning test)
"""

import argparse
import csv
import json
from collections import Counter

import rv_common as R
from stsg.router import Router, fit_router, evaluate
from kg_prompt import predicted_route as v1_rule_route


def v1_scores(y, qs):
    """The v1 regex router only predicts Atr / ER / None."""
    pred = [v1_rule_route(q) for q in qs]
    out = {}
    for lab in ("Atr", "ER"):
        tp = sum(p == lab and t == lab for p, t in zip(pred, y))
        fp = sum(p == lab and t != lab for p, t in zip(pred, y))
        fn = sum(p != lab and t == lab for p, t in zip(pred, y))
        out[lab] = {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn), "tp": tp, "fp": fp, "fn": fn}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--abstain_threshold", type=float, default=0.0)
    args = ap.parse_args()

    B = R.base_dir(args.base_dir)
    od = R.out_dir(B, "router")
    train, dropped = R.load_annotations(B, R.SPLITS["router_pool"])
    print(f"train (router_pool, {len(R.SPLITS['router_pool'])} sets): {len(train)} questions; "
          f"labels={dict(Counter(r['qtype'] for r in train))}; dropped categories={dict(dropped)}")

    tests = {"morning_test": [{"question": r["question"], "qtype": r["qtype"], "question_id": r["question_id"],
                               "set": r["set"], "video_file_path": r["video_file_path"]}
                              for r in R.load_questions(R.default_test_csv(B))]}
    for name in ("dev", "heldout_afternoon", "heldout_evening"):
        tests[name], _ = R.load_annotations(B, R.SPLITS[name])
        print(f"{name}: {len(tests[name])} questions")

    qs, ys = [r["question"] for r in train], [r["qtype"] for r in train]
    groups = [f"{r['set']}/{r['video_file_path']}" for r in train]
    pipe, cvinfo = fit_router(qs, ys, groups=groups)
    router = Router(pipe, abstain_threshold=args.abstain_threshold)
    router.save(od / "router.joblib")
    print("CV:", cvinfo)

    train_text = set(q.strip().lower() for q in qs)
    report = {"train_sets": R.SPLITS["router_pool"], "n_train": len(train),
              "train_label_counts": dict(Counter(ys)), "dropped_categories": dict(dropped),
              "cv": cvinfo, "tests": {}}
    for name, rows in tests.items():
        y = [r["qtype"] for r in rows]
        q = [r["question"] for r in rows]
        pred = router.predict(q)
        ev = evaluate(y, pred)
        ev["n"] = len(rows)
        ev["exact_question_text_seen_in_train"] = sum(x.strip().lower() in train_text for x in q) / max(1, len(q))
        ev["v1_rule_router"] = v1_scores(y, q)
        # accuracy on questions whose exact wording never occurs in train
        unseen = [(t, p) for t, p, x in zip(y, pred, q) if x.strip().lower() not in train_text]
        ev["accuracy_on_unseen_wording"] = (sum(t == p for t, p in unseen) / len(unseen)) if unseen else None
        ev["n_unseen_wording"] = len(unseen)
        report["tests"][name] = ev
        rep = ev["report"]
        print(f"\n== {name} (n={len(rows)}): macro-F1={rep['macro avg']['f1-score']:.3f} "
              f"acc={rep.get('accuracy', float('nan')):.3f}  seen-wording={ev['exact_question_text_seen_in_train']:.1%}"
              f"  acc-unseen-wording={ev['accuracy_on_unseen_wording']}")
        for lab in ("BU", "Atr", "ER", "RR", "CI"):
            m = rep.get(lab, {})
            print(f"   {lab:4s} P={m.get('precision', 0):.3f} R={m.get('recall', 0):.3f} F1={m.get('f1-score', 0):.3f}")
        print("   v1 rules:", {k: f"P={v['precision']:.3f} R={v['recall']:.3f}" for k, v in ev['v1_rule_router'].items()})
        if name == "morning_test":
            with open(od / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["question_id", "set", "qtype", "predicted"])
                for r, p in zip(rows, pred):
                    w.writerow([r["question_id"], r["set"], r["qtype"], p or ""])

    with open(od / "router_eval.json", "w") as f:
        json.dump(report, f, indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else str(o))
    print(f"\nSaved {od/'router.joblib'} and {od/'router_eval.json'}")


if __name__ == "__main__":
    main()
