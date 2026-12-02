"""
rv36 -- INFORMATION TEST for video representations (2026-11-16): a text-only model (no video) reads ONE
representation of a clip and answers its questions. Same model, same questions, only the text differs, so the
score measures how much each FORMAT tells a reader. "none" = question only (what the model guesses from priors).

Input: a folder <rep_dir>/<clip>/<FORMAT>.txt (built locally by replab: R1 ... R9) + the dev question file.
Scoring: judge-free on yes/no questions (stsg.closed_form.polarity, as rv21); "unknown" counts as wrong and its rate
is reported. All answers are saved for later manual / LLM scoring of the open questions.

  python scripts/stage2/rv36_text_qa.py --rep_dir $CAPSTONE_BASE/tmp/rep_compare --formats none R1_current_graph R2_layered ...
Writes results/revision/rep_compare/answers.csv and summary.csv
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import rv_common as R
from stsg.closed_form import is_closed_form, polarity

PROMPT = ("You cannot see the video. Below is an automatically extracted description of a 10-second traffic "
          "video from a fixed camera.\n\n{rep}\n\nAnswer the question in one short sentence, using only the "
          "description. If the description does not contain the information, answer 'unknown'.\n"
          "Question: {q}")
PROMPT_NONE = ("Answer the question about a 10-second traffic video from a fixed camera in one short sentence. "
               "If you cannot know, answer 'unknown'.\nQuestion: {q}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--rep_dir", required=True)
    ap.add_argument("--formats", nargs="+", required=True)
    ap.add_argument("--questions", default="results/revision/questions_dev.jsonl")
    ap.add_argument("--max_chars", type=int, default=9000, help="truncate very long representations (memory)")
    args = ap.parse_args()
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    B = R.base_dir(args.base_dir)
    rep_dir = Path(args.rep_dir)
    clips = sorted(p.name for p in rep_dir.iterdir() if p.is_dir())
    rows = [r for r in R.load_questions(B / args.questions) if R.clip_key(r["set"], r["video_file_path"]) in clips]
    base = str(B / "models" / "base_model")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="auto")
    proc = AutoProcessor.from_pretrained(base)
    model.eval()
    odir = R.out_dir(B, "rep_compare")
    out_p = odir / "answers.csv"
    done = set()
    if out_p.exists():
        done = {(d["format"], d["set"], d["question_id"]) for d in csv.DictReader(open(out_p, encoding="utf-8"))}
    f = open(out_p, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=["format", "set", "question_id", "clip", "qtype", "question", "actual_answer",
                                      "answer", "rep_chars", "truncated"])
    if not done:
        w.writeheader()
    print(f"{len(rows)} questions on {len(clips)} clips; formats {args.formats}", flush=True)
    for fmt in args.formats:
        n = 0
        for r in rows:
            if (fmt, r["set"], str(r["question_id"])) in done:
                continue
            clip = R.clip_key(r["set"], r["video_file_path"])
            rep, trunc = "", False
            if fmt == "none":
                text = PROMPT_NONE.format(q=r["question"])
            else:
                rep = (rep_dir / clip / f"{fmt}.txt").read_text(encoding="utf-8")
                trunc = len(rep) > args.max_chars
                text = PROMPT.format(rep=rep[: args.max_chars], q=r["question"])
            msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
            prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[prompt], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=48, do_sample=False, temperature=None, top_p=None,
                                     top_k=None)
            ans = proc.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            w.writerow({"format": fmt, "set": r["set"], "question_id": r["question_id"], "clip": clip,
                        "qtype": r["qtype"], "question": r["question"], "actual_answer": r.get("actual_answer", ""),
                        "answer": ans, "rep_chars": len(rep), "truncated": trunc})
            f.flush()
            n += 1
        print(f"  {fmt}: {n} new answers", flush=True)
    f.close()

    # judge-free summary on yes/no questions
    data = list(csv.DictReader(open(out_p, encoding="utf-8")))
    by = defaultdict(lambda: {"n": 0, "ok": 0, "unknown": 0, "chars": []})
    for d in data:
        if not is_closed_form(d["question"]):
            continue
        gt = polarity(d["actual_answer"], d["question"])
        if gt is None:
            continue
        s = by[d["format"]]
        s["n"] += 1
        s["chars"].append(int(d["rep_chars"]))
        if "unknown" in d["answer"].lower():
            s["unknown"] += 1
            continue
        s["ok"] += int(polarity(d["answer"], d["question"]) == gt)
    with open(odir / "summary.csv", "w", newline="", encoding="utf-8") as g:
        ww = csv.writer(g)
        ww.writerow(["format", "yes_no_questions", "accuracy", "unknown_rate", "mean_chars"])
        print("\nformat                 n   acc%  unknown%  chars")
        for fmt in args.formats:
            s = by[fmt]
            if not s["n"]:
                continue
            row = [fmt, s["n"], round(100 * s["ok"] / s["n"], 1), round(100 * s["unknown"] / s["n"], 1),
                   round(sum(s["chars"]) / len(s["chars"]))]
            ww.writerow(row)
            print(f"{fmt:<20} {row[1]:>4} {row[2]:>6} {row[3]:>8} {row[4]:>6}")


if __name__ == "__main__":
    main()
