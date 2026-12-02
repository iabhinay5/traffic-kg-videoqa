"""
rv21 — judge-free accuracy on closed-form (yes/no) questions (reviewer concern C6).

A prediction is correct iff its yes/no polarity equals the ground truth's
(stsg/closed_form.py). Rows where either polarity is undetermined are excluded;
coverage is reported. Restricted to BU / ER / CI: Atr and RR have too few
yes/no questions, and RR's "which happened first" yes/no forms are ambiguous.

With --baseline, also gives paired exact McNemar tests on the rows covered in both.

  python scripts/stage2/rv21_judge_free.py --inputs "results/revision/runs/qwen3b_ft/*.csv" \
      --baseline results/revision/runs/qwen3b_ft/none__overall_judged.csv
"""

import argparse
import glob
from pathlib import Path

import pandas as pd

import rv_common as R
from stsg.closed_form import is_closed_form, polarity

QTYPES = ["BU", "ER", "CI"]


def judge_free(df):
    df = df[df.qtype.isin(QTYPES)].copy()
    df = df[df.question.map(is_closed_form)]
    df["pg"] = [polarity(a, q) for a, q in zip(df.actual_answer, df.question)]
    df["pp"] = [polarity(a, q) for a, q in zip(df.generated_answer, df.question)]
    df = df[df.pg.notna() & df.pp.notna()]
    df["jf"] = (df.pg == df.pp).astype(int)
    return df


def mcnemar(a, b):
    from scipy.stats import binomtest
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--baseline", default=None)
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)

    def resolve(p):
        return p if Path(p).is_absolute() else str(B / p)
    files = sorted({f for pat in args.inputs for f in glob.glob(resolve(pat))})
    base = judge_free(pd.read_csv(resolve(args.baseline))) if args.baseline else None
    rows = []
    for f in files:
        raw = pd.read_csv(f)
        jf = judge_free(raw)
        rec = {"file": Path(f).name, "n_total": len(raw), "n_covered": len(jf)}
        for qt in QTYPES:
            s = jf[jf.qtype == qt]
            rec[f"{qt}_n"] = len(s)
            rec[f"{qt}_acc"] = round(100 * s.jf.mean(), 1) if len(s) else None
        rec["all_acc"] = round(100 * jf.jf.mean(), 1) if len(jf) else None
        if "judge_score" in jf.columns:
            rec["agree_with_judge"] = round(100 * (jf.jf == jf.judge_score).mean(), 1)
        if base is not None:
            m = jf.merge(base[["question_id", "set", "jf"]], on=["question_id", "set"], suffixes=("", "_b"))
            for qt in QTYPES + ["all"]:
                s = m if qt == "all" else m[m.qtype == qt]
                if len(s):
                    n01, n10, p = mcnemar(s.jf_b.values, s.jf.values)
                    rec[f"{qt}_delta_vs_base"] = round(100 * (s.jf.mean() - s.jf_b.mean()), 1)
                    rec[f"{qt}_p"] = float(f"{p:.2g}")
        rows.append(rec)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    od = R.out_dir(B, "judge_free")
    # one summary per (backbone, question set), e.g. qwen3b_ft__questions_eval_afternoon.csv
    stems = sorted({Path(f).stem.split("__", 1)[-1] for f in files})
    name = f"{Path(files[0]).parent.name}__{'+'.join(stems)}.csv" if files else "judge_free_summary.csv"
    out.to_csv(od / name, index=False)
    print("saved", od / name)


if __name__ == "__main__":
    main()
