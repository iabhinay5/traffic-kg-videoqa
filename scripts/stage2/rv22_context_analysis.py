"""
rv22 — three diagnostics on finished runs (CPU only, judge-free, closed-form questions):

1. graph vs VLM   On questions a graph template can answer (closed_form.graph_answer), is the frozen
                  graph more often right than the VLM? Hybrid = graph answer where a template fires,
                  VLM answer elsewhere; compared with the VLM alone on the same rows (paired McNemar).
2. sensitivity    How often does adding context change the VLM's answer (text, and yes/no polarity)?
                  Of the polarity flips, how many fix a wrong answer and how many break a right one?
3. flip causes    For flips on template questions: was the graph's own answer right or wrong? A
                  flip toward the graph's wrong answer is a perception error; a flip away from the
                  graph's right answer is misuse. All flips are written to a CSV for reading.

  python scripts/stage2/rv22_context_analysis.py --questions_stem questions_eval_afternoon --ctx stsg v1_flat
  python scripts/stage2/rv22_context_analysis.py --questions_stem overall_judged            # check 1 only
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

import rv_common as R
from stsg.closed_form import graph_answer, is_closed_form, polarity
from stsg.graph import load_graph
from rv21_judge_free import mcnemar

KEY = ["question_id", "set"]


def load_run(B, backbone, cond, stem):
    f = B / "results" / "revision" / "runs" / backbone / f"{cond}__{stem}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f, dtype={"question_id": str}).fillna("")
    df = df[~df.generated_answer.str.startswith("ERROR")]
    return df


def with_polarity(df):
    df = df[df.question.map(is_closed_form)].copy()
    df["pg"] = [polarity(a, q) for a, q in zip(df.actual_answer, df.question)]
    df["pp"] = [polarity(a, q) for a, q in zip(df.generated_answer, df.question)]
    return df


def graph_answers(B, df):
    gdir = B / "results" / "revision" / "stsg" / "graphs"
    cache, out = {}, []
    for s, v, q in zip(df.set, df.video_file_path, df.question):
        k = R.clip_key(s, v)
        if k not in cache:
            p = gdir / f"{k}.json"
            cache[k] = load_graph(p) if p.exists() else None
        out.append(graph_answer(cache[k], q) if cache[k] is not None else (None, None))
    df = df.copy()
    df["g_pol"] = [a for a, _ in out]
    df["template"] = [t for _, t in out]
    return df


def pct(x):
    return round(100 * float(x), 1)


def check1(base):
    print("\n== 1. graph vs VLM on template questions (judge-free) ==")
    d = base[base.pg.notna()]
    t = d[d.g_pol.notna()]
    print(f"closed-form rows with a decidable ground truth: {len(d)}; a graph template fires on {len(t)} "
          f"({pct(len(t) / max(1, len(d)))}%)")
    rows = []
    for name, g in list(t.groupby("template")) + [("ALL TEMPLATES", t)]:
        vlm = (g.pp == g.pg)                      # undetermined VLM polarity counts as wrong here
        gr = (g.g_pol == g.pg)
        n01, n10, p = mcnemar(vlm.astype(int).values, gr.astype(int).values)
        rows.append({"template": name, "n": len(g), "gt_yes_share": pct((g.pg == 1).mean()),
                     "vlm_acc": pct(vlm.mean()), "graph_acc": pct(gr.mean()),
                     "graph_minus_vlm": pct(gr.mean() - vlm.mean()), "p": float(f"{p:.2g}")})
    print(pd.DataFrame(rows).to_string(index=False))
    # hybrid over all judge-free rows (graph where a template fires, VLM elsewhere)
    dd = d[d.pp.notna() | d.g_pol.notna()]
    vlm_ok = (dd.pp == dd.pg).astype(int)
    hyb_ok = ((dd.g_pol.where(dd.g_pol.notna(), dd.pp)) == dd.pg).astype(int)
    n01, n10, p = mcnemar(vlm_ok.values, hyb_ok.values)
    print(f"hybrid vs VLM over {len(dd)} closed-form rows: VLM {pct(vlm_ok.mean())} -> hybrid {pct(hyb_ok.mean())} "
          f"({'+' if hyb_ok.mean() >= vlm_ok.mean() else ''}{pct(hyb_ok.mean() - vlm_ok.mean())} pp, "
          f"fixed {n01}, broken {n10}, McNemar p={p:.2g})")


def check2_3(base, ctx_df, cond, od):
    print(f"\n== 2. sensitivity: {cond} vs none ==")
    m = base.merge(ctx_df[KEY + ["generated_answer", "context", "pp"]], on=KEY, suffixes=("", "_c"))
    norm = lambda s: " ".join(str(s).lower().split())
    changed = m.generated_answer.map(norm) != m.generated_answer_c.map(norm)
    has_ctx = m.context_c.astype(str).str.len() > 0
    d = m[m.pg.notna() & m.pp.notna() & m.pp_c.notna()]
    flip = d.pp != d.pp_c
    fixed = flip & (d.pp_c == d.pg)
    broke = flip & (d.pp == d.pg)
    print(f"rows {len(m)}; context given {pct(has_ctx.mean())}%; answer text changed {pct(changed.mean())}% "
          f"(with context: {pct(changed[has_ctx].mean())}%)")
    print(f"judge-free rows {len(d)}: polarity flipped {int(flip.sum())} ({pct(flip.mean())}%) -> "
          f"fixed {int(fixed.sum())}, broke {int(broke.sum())}")
    by = d.assign(flip=flip, fixed=fixed, broke=broke).groupby("qtype")[["flip", "fixed", "broke"]].sum()
    by["n"] = d.groupby("qtype").size()
    print(by.to_string())

    print(f"\n== 3. flip causes ({cond}) ==")
    f = d[flip].copy()
    f["outcome"] = ["fixed" if c else "broke" for c in (f.pp_c == f.pg)]

    def cause(r):
        if pd.isna(r.g_pol):
            return "no template (read manually)"
        g_right = r.g_pol == r.pg
        toward_graph = r.pp_c == r.g_pol
        if toward_graph:
            return "followed graph, graph right" if g_right else "followed graph, graph WRONG (perception)"
        return "went against graph, graph right (misuse)" if g_right else "went against wrong graph"
    f["cause"] = [cause(r) for r in f.itertuples()]
    print(pd.crosstab(f.cause, f.outcome, margins=True).to_string())
    out = od / f"flips_{cond}.csv"
    f[["set", "question_id", "qtype", "template", "question", "actual_answer", "generated_answer",
       "generated_answer_c", "g_pol", "pg", "outcome", "cause", "context_c"]] \
        .rename(columns={"generated_answer": "answer_none", "generated_answer_c": f"answer_{cond}",
                         "g_pol": "graph_polarity", "pg": "gt_polarity", "context_c": "context"}).to_csv(out, index=False)
    print("flips ->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--backbone", default="qwen3b_ft")
    ap.add_argument("--questions_stem", required=True)
    ap.add_argument("--ctx", nargs="*", default=["stsg"], help="context conditions compared with none")
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    od = R.out_dir(B, "analysis", f"{args.backbone}__{args.questions_stem}")

    none = load_run(B, args.backbone, "none", args.questions_stem)
    if none is None:
        raise SystemExit("no 'none' run for this question set")
    base = graph_answers(B, with_polarity(none))
    print(f"{args.backbone} / {args.questions_stem}: {len(none)} rows, {len(base)} closed-form")
    check1(base)
    for cond in args.ctx:
        c = load_run(B, args.backbone, cond, args.questions_stem)
        if c is None:
            print(f"\n(no {cond} run for {args.questions_stem}; checks 2-3 skipped)")
            continue
        check2_3(base, with_polarity(c), cond, od)


if __name__ == "__main__":
    main()
