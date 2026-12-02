"""
local_judge_rejudge.py — Deterministic local LLM judge (SERVER / GPU).

Re-judges all result CSVs with ONE strong text-only LLM running locally on the
GPU. No API, no rate limits, no cost. Because generation is greedy
(do_sample=False), the same input always yields the same score — this ELIMINATES
the cross-session judge variability that the earlier Groq-based numbers suffered
from.

Judge model (independent of every evaluated model — no circularity):
  default: Qwen/Qwen2.5-32B-Instruct   (~18 GB in 4-bit, fits 48 GB A6000)
  lighter: Qwen/Qwen2.5-14B-Instruct   (~28 GB in bf16, no quant lib needed)
  heavier: meta-llama/Llama-3.3-70B-Instruct (~40 GB in 4-bit; matches the name
           the draft report cites, but a larger download)

Checkpoint / resume: progress saved after every row to a .ckpt.jsonl sidecar.
If the job is killed, just relaunch the SAME command — it resumes instantly.

Typical server usage (inside tmux so it survives disconnect):
  conda activate capstone
  export CUDA_VISIBLE_DEVICES=6
  # smoke test first (5 rows/file, ~1 min after model load):
  python scripts/stage1/local_judge_rejudge.py --limit 5
  # full run:
  python scripts/stage1/local_judge_rejudge.py
  # robustness re-run with a stricter judge:
  python scripts/stage1/local_judge_rejudge.py --strict

Outputs (in --results_dir):
  overall_rejudged.csv / ablation_FT_rejudged.csv / ablation_rejudged.csv
  rejudge_summary.txt        (strict run appends "_strict")
"""

import os
import sys
import json
import hashlib
import argparse
from pathlib import Path

import pandas as pd

QTYPE_WEIGHTS = {"BU": 1.0, "Atr": 1.2, "ER": 1.3, "RR": 1.3, "CI": 1.5}

FILES = {
    "overall":     "overall_judged.csv",
    "ablation_FT": "ablation_FT_judged.csv",
    "ablation_ZS": "ablation_judged.csv",
}

JUDGE_SYSTEM_LENIENT = (
    "You are an expert evaluator for video question answering. "
    "Judge whether a predicted answer is semantically correct given the "
    "ground-truth answer. Consider paraphrases, synonyms, and partial matches "
    "as correct. Respond with ONLY '1' if correct or '0' if incorrect. "
    "Do not explain."
)
JUDGE_SYSTEM_STRICT = (
    "You are a strict evaluator for video question answering. Judge whether the "
    "prediction states the SAME specific answer as the ground truth. Synonyms "
    "and paraphrases of the same answer count as correct. Respond '0' if the "
    "prediction is vague, only partially correct, omits the key detail asked "
    "for, or names a different attribute/value than the ground truth. Respond "
    "with ONLY '1' or '0'. Do not explain."
)
JUDGE_TEMPLATE = (
    "Question: {question}\n"
    "Ground Truth: {ground_truth}\n"
    "Prediction: {prediction}\n\n"
    "Is the prediction semantically correct? Answer 1 or 0:"
)


def load_model(model_name, four_bit):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = dict(device_map="auto", torch_dtype=torch.bfloat16)
    if four_bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        kwargs.pop("torch_dtype")
    print(f"Loading judge: {model_name} (4bit={four_bit}) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tok


def judge_one(model, tok, system_prompt, question, ground_truth, prediction):
    import torch
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": JUDGE_TEMPLATE.format(
            question=question, ground_truth=ground_truth, prediction=prediction)},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=2, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    resp = tok.decode(out[0][inputs["input_ids"].shape[1]:],
                      skip_special_tokens=True).strip()
    return 1 if resp.startswith("1") else 0


def _row_key(row_dict):
    """Stable identity for a row, independent of its position in the file
    AND sensitive to the row's actual content. Two failure modes have
    already corrupted a re-judge in this project and both are closed here:

    1. Position-keying: reusing a checkpoint against a differently-sized/
       reordered file silently applied row N's old cached score to whatever
       new row now sits at position N. Fixed previously by keying on
       (condition, question_id) instead of position.

    2. Content-staleness: keying on (condition, question_id) alone is NOT
       enough — if a CSV is regenerated (e.g. a full pipeline re-run with a
       fixed KG cache) under the SAME filename, the question_ids are
       unchanged but generated_answer is different, and a stale checkpoint
       from the previous run silently "resumes" as 100% complete, reusing
       every old score against new answers. This happened in practice:
       forgetting to clear an old .{stem}.ckpt.jsonl file caused a full
       4,058-row re-judge to instantly report the OLD numbers.

    Fix: always fold a hash of (question, actual_answer, generated_answer)
    into the key. A checkpoint can only be legitimately reused if the
    content is byte-identical to what was actually judged — which is
    exactly the case that SHOULD be safe to skip (true resume-after-
    interruption), and nothing else."""
    content_hash = hashlib.sha1(
        f"{row_dict.get('question','')}|{row_dict.get('actual_answer','')}|"
        f"{row_dict.get('generated_answer','')}".encode("utf-8")
    ).hexdigest()[:16]
    if "condition" in row_dict and "question_id" in row_dict:
        return f"{row_dict['condition']}|{row_dict['question_id']}|{content_hash}"
    if "question_id" in row_dict:
        return f"{row_dict['question_id']}|{content_hash}"
    return "sha1:" + content_hash


def load_checkpoint(ckpt_path):
    done = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "key" not in rec:
                    continue  # old position-keyed checkpoint format — do not trust, rejudge fresh
                done[str(rec["key"])] = int(rec["score"])
            except Exception:
                pass
    return done


def rejudge_file(model, tok, system_prompt, in_path, out_path, ckpt_path, limit):
    df = pd.read_csv(in_path)
    if limit:
        df = df.head(limit).copy()
    n = len(df)
    done = load_checkpoint(ckpt_path)
    row_dicts = df.to_dict("records")
    keys = [_row_key(rd) for rd in row_dicts]
    n_dupe = len(keys) - len(set(keys))
    if n_dupe:
        print(f"    WARNING: {n_dupe} duplicate row keys in {in_path.name} — "
              f"checkpoint resume may be ambiguous for those rows.", flush=True)
    print(f"\n>>> {in_path.name}: {n} rows ({sum(1 for k in keys if k in done)} checkpointed) "
          f"-> {out_path.name}", flush=True)

    scores = [done.get(k) for k in keys]
    ckpt_f = open(ckpt_path, "a", encoding="utf-8")
    for i, row in enumerate(df.itertuples(index=False)):
        if scores[i] is not None:
            continue
        scores[i] = judge_one(model, tok, system_prompt,
                              str(row.question), str(row.actual_answer),
                              str(row.generated_answer))
        ckpt_f.write(json.dumps({"key": keys[i], "score": scores[i]}) + "\n")
        ckpt_f.flush()
        if (i + 1) % 50 == 0:
            filled = [x for x in scores if x is not None]
            print(f"    [{i+1}/{n}] running acc: "
                  f"{100*sum(filled)/len(filled):.1f}%", flush=True)
    ckpt_f.close()
    df["judge_score"] = scores
    df.to_csv(out_path, index=False)
    print(f"    DONE: {sum(scores)}/{n} = {100*sum(scores)/n:.2f}%", flush=True)
    return df


def summarize_overall(df):
    lines = ["Per-category (overall file):"]
    num = den = tc = tn = 0
    for qt in ["BU", "Atr", "ER", "RR", "CI"]:
        sub = df[df["qtype"] == qt]
        if len(sub) == 0:
            continue
        c, nn, w = int(sub["judge_score"].sum()), len(sub), QTYPE_WEIGHTS[qt]
        lines.append(f"  {qt:4s}: {c}/{nn} = {100*c/nn:5.1f}%  (w={w})")
        num += c*w; den += nn*w; tc += c; tn += nn
    lines.append(f"  Weighted overall   = {100*num/den:.2f}%")
    lines.append(f"  Unweighted overall = {100*tc/tn:.2f}%  ({tc}/{tn})")
    return "\n".join(lines)


def summarize_conditions(df):
    g = (df.groupby("condition")
           .agg(correct=("judge_score", "sum"), total=("judge_score", "count")))
    g["acc"] = 100 * g["correct"] / g["total"]
    return g.to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--bf16", action="store_true",
                    help="load in bf16 instead of 4-bit (use for <=14B models)")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--files", nargs="*", choices=list(FILES.keys()),
                    default=list(FILES.keys()))
    ap.add_argument("--results_dir", default="results/sync_for_report")
    ap.add_argument("--input", default=None,
                    help="judge a SINGLE arbitrary CSV (needs columns question, "
                         "actual_answer, generated_answer). Ignores --files.")
    ap.add_argument("--output", default=None,
                    help="output path when using --input")
    args = ap.parse_args()

    # ── Single-file mode (e.g. the no-KG overall baseline) ───────────────────
    if args.input:
        model, tok = load_model(args.model, four_bit=not args.bf16)
        system_prompt = JUDGE_SYSTEM_STRICT if args.strict else JUDGE_SYSTEM_LENIENT
        tag = "_strict" if args.strict else ""
        inp = Path(args.input)
        outp = Path(args.output) if args.output else \
            inp.with_name(inp.stem + "_judged" + tag + ".csv")
        ckpt = inp.with_name("." + inp.stem + tag + ".ckpt.jsonl")
        df = rejudge_file(model, tok, system_prompt, inp, outp, ckpt, args.limit)
        print(f"\n=== {inp.name} ({'STRICT' if args.strict else 'LENIENT'}) ===")
        if "qtype" in df.columns:
            print(summarize_overall(df))
        elif "condition" in df.columns:
            print(summarize_conditions(df))
        else:
            print(f"Accuracy = {100*df['judge_score'].mean():.2f}%")
        return

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        sys.exit(f"ERROR: results dir not found: {results_dir.resolve()}")

    model, tok = load_model(args.model, four_bit=not args.bf16)
    system_prompt = JUDGE_SYSTEM_STRICT if args.strict else JUDGE_SYSTEM_LENIENT
    tag = "_strict" if args.strict else ""
    mode = "STRICT" if args.strict else "LENIENT"
    print(f"Judge={args.model}  mode={mode}  files={args.files}", flush=True)

    results = {}
    for key in args.files:
        results[key] = rejudge_file(
            model, tok, system_prompt,
            results_dir / FILES[key],
            results_dir / f"{key}_rejudged{tag}.csv",
            results_dir / f".{key}{tag}.ckpt.jsonl",
            args.limit)

    out = [f"=== LOCAL RE-JUDGE SUMMARY ===",
           f"Judge model : {args.model}", f"Mode        : {mode}",
           f"Decoding    : greedy (do_sample=False) — deterministic", ""]
    if "overall" in results:
        out.append(summarize_overall(results["overall"]) + "\n")
    if "ablation_FT" in results:
        out.append("Ablation (Fine-Tuned backbone):")
        out.append(summarize_conditions(results["ablation_FT"]) + "\n")
    if "ablation_ZS" in results:
        out.append("Ablation (Zero-Shot backbone):")
        out.append(summarize_conditions(results["ablation_ZS"]) + "\n")
    summary = "\n".join(out)
    (results_dir / f"rejudge_summary{tag}.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"\nSaved *_rejudged{tag}.csv + rejudge_summary{tag}.txt in {results_dir}")


if __name__ == "__main__":
    main()
