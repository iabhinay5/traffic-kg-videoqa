"""
rv32 — CPU-only preview of the answer-first context (stsg/summary.py, condition stsg_af) on dev graphs.
Prints old (retrieve) vs answer-first contexts side by side for a few questions per qtype, plus
context-rate and length statistics over all dev questions. Read-only.

  python scripts/stage2/rv32_af_preview.py --graph_tag _det [--per_qtype 3] [--seed 0]
"""

import argparse
import random
from collections import defaultdict
from statistics import mean

import rv_common as R
from stsg.graph import load_graph
from stsg.retrieve import retrieve
from stsg.summary import answer_first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--graph_tag", default="_det")
    ap.add_argument("--per_qtype", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    gdir = B / "results" / "revision" / "stsg" / ("graphs" + args.graph_tag)
    rows = R.load_questions(B / "results" / "revision" / "questions_dev.jsonl")
    cache = {}

    def G(r):
        k = R.clip_key(r["set"], r["video_file_path"])
        if k not in cache:
            p = gdir / f"{k}.json"
            cache[k] = load_graph(p) if p.exists() else None
        return cache[k]

    stats = defaultdict(lambda: {"n": 0, "old": 0, "af": 0, "sent": 0, "old_len": [], "af_len": []})
    for r in rows:
        g = G(r)
        if g is None:
            continue
        s = stats[r["qtype"]]
        s["n"] += 1
        old = retrieve(g, r["question"]).text or ""
        af, _ = answer_first(g, r["question"])
        af = af or ""
        s["old"] += bool(old)
        s["af"] += bool(af)
        s["sent"] += any(l.startswith("- ") for l in af.split(chr(10)))
        if old:
            s["old_len"].append(len(old))
        if af:
            s["af_len"].append(len(af))
    print("qtype   n  ctx_old  ctx_af  with_sentences  mean_chars_old  mean_chars_af")
    for qt, s in sorted(stats.items()):
        print(f"{qt:5} {s['n']:4} {s['old'] / s['n']:7.2f} {s['af'] / s['n']:7.2f} {s['sent'] / s['n']:15.2f} "
              f"{mean(s['old_len']) if s['old_len'] else 0:15.0f} {mean(s['af_len']) if s['af_len'] else 0:14.0f}")

    rnd = random.Random(args.seed)
    by = defaultdict(list)
    for r in rows:
        if G(r) is not None and r["qtype"] in ("BU", "ER", "CI", "RR"):
            by[r["qtype"]].append(r)
    for qt in sorted(by):
        for r in rnd.sample(by[qt], min(args.per_qtype, len(by[qt]))):
            af, _ = answer_first(G(r), r["question"])
            print(f"\n[{qt}] {R.clip_key(r['set'], r['video_file_path'])}: {r['question']}")
            print(f"  GT: {str(r.get('actual_answer', ''))[:100]}")
            print("  " + (af or "(no context)").replace("\n", "\n  "))


if __name__ == "__main__":
    main()
