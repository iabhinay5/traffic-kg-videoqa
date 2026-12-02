"""
rv29 — contexts for the headroom test (PLAN.md §6, experiment 1d): do correct, human-written facts
about the clip help the VLM at all?

For each question q on clip c:
  loo_gt     the OTHER questions on c with their dataset answers ("Q: ... A: ..."), i.e. correct facts
             about this clip written by the dataset annotators. Near-duplicates of q are dropped
             (content-word Jaccard >= DUP_JACCARD with q), so q's own answer does not leak in.
  loo_other  the same number of Q/A pairs from a DIFFERENT clip of the same camera (deterministic:
             the next clip in sorted order that has enough questions). Same format and length, wrong
             content: the control that separates "correct facts help" from "any Q/A text helps".
Both use the same header and at most MAX_FACTS pairs.

  python scripts/stage2/rv29_loo_prep.py --questions results/revision/questions_eval_afternoon.jsonl
writes results/revision/loo_context.json  {"set|question_id": {"loo_gt": text, "loo_other": text}}
"""

import argparse
import json
import re
from collections import defaultdict

import rv_common as R

HEADER = "Scene facts for this video:"
MAX_FACTS = 12
DUP_JACCARD = 0.5
STOP = set("""a an the is are was were be been being do does did of in on at to for from with by and or
not no any there this that these those it its video clip scene what which who how many much
than then before after during while as into onto over under""".split())


def words(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 1}


def jacc(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def pair(r):
    return f"Q: {r['question'].strip()} A: {str(r.get('actual_answer', '')).strip()}"


def block(lines):
    return HEADER + "\n" + "\n".join(f"- {x}" for x in lines) if lines else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--questions", required=True)
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    qp = args.questions if args.questions.startswith("/") or ":" in args.questions else B / args.questions
    rows = R.load_questions(qp)
    by_clip = defaultdict(list)
    for r in rows:
        by_clip[R.clip_key(r["set"], r["video_file_path"])].append(r)
    for k in by_clip:
        by_clip[k].sort(key=lambda r: str(r["question_id"]))
    clips_by_set = defaultdict(list)
    for k in sorted(by_clip):
        clips_by_set[k.split("__")[0]].append(k)

    out, n_dup, n_facts, n_other_short = {}, 0, [], 0
    for k, qs in by_clip.items():
        for r in qs:
            wq = words(r["question"])
            others = [o for o in qs if o is not r]
            keep = [o for o in others if jacc(wq, words(o["question"])) < DUP_JACCARD]
            n_dup += len(others) - len(keep)
            keep = keep[:MAX_FACTS]
            n = len(keep)
            n_facts.append(n)
            # control: the next clip of the same camera with at least n questions
            cams = clips_by_set[k.split("__")[0]]
            i = cams.index(k)
            other = next((cams[(i + j) % len(cams)] for j in range(1, len(cams))
                          if len(by_clip[cams[(i + j) % len(cams)]]) >= n), None)
            ctrl = by_clip[other][:n] if other else []
            if len(ctrl) < n:
                n_other_short += 1
            out[f"{r['set']}|{r['question_id']}"] = {"loo_gt": block([pair(o) for o in keep]),
                                                      "loo_other": block([pair(o) for o in ctrl]),
                                                      "other_clip": other}
    dst = B / "results" / "revision" / "loo_context.json"
    json.dump(out, open(dst, "w"), indent=0)
    print(f"{len(rows)} questions on {len(by_clip)} clips; facts per question: mean "
          f"{sum(n_facts) / len(n_facts):.1f}, min {min(n_facts)}, max {max(n_facts)}; "
          f"near-duplicates dropped {n_dup}; control shorter than loo_gt for {n_other_short} questions -> {dst}")


if __name__ == "__main__":
    main()
