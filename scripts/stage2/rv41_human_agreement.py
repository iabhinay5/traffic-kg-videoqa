"""
rv41 — agreement between the two human annotators and every automatic judge.

Inputs (results/revision/human_validation/): key.csv, labels_<A>.csv, labels_<B>.csv,
optionally labels_ADJ.csv (adjudicated labels for the items the two disagreed on).
Judge outputs are read from results/revision/judged/<judge>/<backbone>__<condition>__<stem>.csv.

Reports
  1. human-human: raw agreement, Cohen's kappa (overall, per question type), ground-truth-wrong flags
  2. gold = agreed labels (+ adjudicated); each judge and the judge-free metric vs gold:
     kappa, accuracy, per question type
  3. differential bias: judge accuracy minus human accuracy PER CONDITION — a judge that is more
     lenient to one system than humans are would inflate that system's gain
  4. human-measured accuracy per condition with Wilson 95% CIs

  python scripts/stage2/rv41_human_agreement.py --annotators A1 A2
"""

import argparse
import glob
import json

import numpy as np
import pandas as pd

import rv_common as R
from stsg.closed_form import is_closed_form, polarity


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) > 1 else float("nan")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--annotators", nargs=2, default=["A1", "A2"])
    ap.add_argument("--questions_stem", default="overall_judged")
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    hd = B / "results" / "revision" / "human_validation"
    key = pd.read_csv(hd / "key.csv", dtype=str)
    a, b = args.annotators
    la = pd.read_csv(hd / f"labels_{a}.csv", dtype={"sample_id": str})
    lb = pd.read_csv(hd / f"labels_{b}.csv", dtype={"sample_id": str})
    # shared items carry both labels; split items only their one annotator's (the other side is NaN)
    df = key.merge(la[["sample_id", "human_label", "gt_wrong"]], on="sample_id", how="left") \
            .merge(lb[["sample_id", "human_label", "gt_wrong"]], on="sample_id", how="left", suffixes=("_a", "_b"))
    df = df[df.human_label_a.notna() | df.human_label_b.notna()]
    rep = {"n_items": len(df), "n_shared": int((df.human_label_a.notna() & df.human_label_b.notna()).sum())}

    shared = df[df.human_label_a.notna() & df.human_label_b.notna()]
    both = shared[shared.human_label_a.isin([0, 1]) & shared.human_label_b.isin([0, 1])].copy()
    rep["human_human"] = {
        "n_both_decided": len(both),
        "raw_agreement": round(float((both.human_label_a == both.human_label_b).mean()), 4),
        "kappa": round(kappa(both.human_label_a, both.human_label_b), 3),
        "per_qtype_kappa": {qt: round(kappa(g.human_label_a, g.human_label_b), 3) for qt, g in both.groupby("qtype")},
        "cant_tell_rate": {a: float((df.human_label_a.dropna() == -1).mean()),
                           b: float((df.human_label_b.dropna() == -1).mean())},
        "gt_flagged_wrong_by_either": float(((df.gt_wrong_a == 1) | (df.gt_wrong_b == 1)).mean()),
        "gt_flagged_wrong_by_both_on_shared": float(((shared.gt_wrong_a == 1) & (shared.gt_wrong_b == 1)).mean()),
    }

    # gold labels: shared items where both agree (then adjudication if provided); split items take
    # their one annotator's label
    both["gold"] = np.where(both.human_label_a == both.human_label_b, both.human_label_a, np.nan)
    adj = hd / "labels_ADJ.csv"
    if adj.exists():
        ad = pd.read_csv(adj, dtype={"sample_id": str}).set_index("sample_id")["human_label"]
        m = both.gold.isna() & both.sample_id.isin(ad.index)
        both.loc[m, "gold"] = both.loc[m, "sample_id"].map(ad)
    single = df[df.human_label_a.isna() | df.human_label_b.isna()].copy()
    single["gold"] = single.human_label_a.fillna(single.human_label_b)
    gold = pd.concat([both, single])
    gold = gold[gold.gold.isin([0, 1])].copy()
    gold["gold"] = gold.gold.astype(int)
    rep["gold"] = {"n": len(gold), "from_shared": int(both.gold.isin([0, 1]).sum()),
                   "from_single": int(single.gold.isin([0, 1]).sum()), "adjudicated_file_used": adj.exists(),
                   "n_disagreements_unresolved": int(both.gold.isna().sum())}

    # attach generated text (for judge-free metric) and every judge's score
    runs = {}
    for cond in gold.condition.unique():
        bb = gold[gold.condition == cond].backbone.iloc[0]
        f = B / "results" / "revision" / "runs" / bb / f"{cond}__{args.questions_stem}.csv"
        runs[cond] = pd.read_csv(f, dtype={"question_id": str}).fillna("")
    text = pd.concat([d.assign(condition=c)[["condition", "question_id", "set", "question",
                                             "actual_answer", "generated_answer"]]
                      for c, d in runs.items()])
    gold = gold.merge(text, on=["condition", "question_id", "set"], how="left")

    judges = {}
    for jdir in sorted((B / "results" / "revision" / "judged").glob("*")):
        scores = {}
        for cond in gold.condition.unique():
            bb = gold[gold.condition == cond].backbone.iloc[0]
            for f in glob.glob(str(jdir / f"{bb}__{cond}__{args.questions_stem}.csv")):
                j = pd.read_csv(f, dtype={"question_id": str})
                for q, s, sc in zip(j.question_id, j.set, j.judge_score):
                    scores[(cond, q, s)] = int(sc)
        col = [scores.get((c, q, s)) for c, q, s in zip(gold.condition, gold.question_id, gold.set)]
        if any(v is not None for v in col):
            judges[jdir.name] = col

    rep["judges_vs_gold"] = {}
    for name, col in judges.items():
        g = gold.assign(j=col).dropna(subset=["j"])
        g["j"] = g.j.astype(int)
        rep["judges_vs_gold"][name] = {
            "n": len(g), "kappa": round(kappa(g.gold, g.j), 3),
            "accuracy": round(float((g.gold == g.j).mean()), 4),
            "per_qtype_kappa": {qt: round(kappa(x.gold, x.j), 3) for qt, x in g.groupby("qtype")},
            "judge_minus_human_acc_by_condition_pp": {
                c: round(100 * (x.j.mean() - x.gold.mean()), 1) for c, x in g.groupby("condition")},
        }
    if judges:
        mat = pd.DataFrame(judges)
        maj = (mat.mean(axis=1) >= 0.5).astype(int)
        ok = mat.notna().all(axis=1)
        rep["judges_vs_gold"]["panel_majority"] = {
            "n": int(ok.sum()), "kappa": round(kappa(gold.gold[ok.values], maj[ok]), 3),
            "accuracy": round(float((gold.gold[ok.values].values == maj[ok].values).mean()), 4)}

    jf = gold[gold.question.map(is_closed_form)].copy()
    jf["pg"] = [polarity(x, q) for x, q in zip(jf.actual_answer, jf.question)]
    jf["pp"] = [polarity(x, q) for x, q in zip(jf.generated_answer, jf.question)]
    jf = jf[jf.pg.notna() & jf.pp.notna()]
    jf["j"] = (jf.pg == jf.pp).astype(int)
    rep["judge_free_vs_gold"] = {"n": len(jf), "kappa": round(kappa(jf.gold, jf.j), 3) if len(jf) else None,
                                 "accuracy": round(float((jf.gold == jf.j).mean()), 4) if len(jf) else None}

    rep["human_accuracy_by_condition"] = {}
    for c, g in gold.groupby("condition"):
        k, n = int(g.gold.sum()), len(g)
        lo, hi = wilson(k, n)
        rep["human_accuracy_by_condition"][c] = {
            "n": n, "acc": round(100 * k / n, 1), "ci95": [round(lo, 1), round(hi, 1)],
            "by_qtype": {qt: round(100 * x.gold.mean(), 1) for qt, x in g.groupby("qtype")}}

    out = hd / "agreement_report.json"
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
