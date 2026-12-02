"""
rv20 — cross-family LLM judge panel (answers reviewer concern C5).

Scores each (question, ground truth, prediction) with one judge at a time:
the judge's next-token logits for "1" vs "0" after the rubric prompt, batched,
no sampling -> deterministic. Same rubric text as the old local judge
(scripts/stage1/local_judge_rejudge.py), so qwen14b here continues the old numbers;
--check_old measures how closely it reproduces them.

Judges (preset names):
  qwen14b    Qwen/Qwen2.5-14B-Instruct        bf16   (same family as the VLM — continuity only)
  phi4       microsoft/phi-4                   bf16   (ungated)
  gemma27b   google/gemma-2-27b-it             4-bit  (gated: accept licence on HF + huggingface-cli login)
  llama70b   meta-llama/Llama-3.3-70B-Instruct 4-bit  (gated, ~40 GB in 4-bit)
  mistral24b mistralai/Mistral-Small-24B-Instruct-2501 4-bit

  python scripts/stage2/rv20_judge_panel.py --judge phi4 --inputs "results/revision/runs/qwen3b_ft/*.csv"
  python scripts/stage2/rv20_judge_panel.py --judge qwen14b --inputs results/sync_for_report/overall_rejudged.csv --check_old
Outputs: results/revision/judged/<judge>[_strict]/<input stem>.csv  (+ .ckpt.jsonl sidecar)
"""

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

import rv_common as R

JUDGES = {
    "qwen14b": ("Qwen/Qwen2.5-14B-Instruct", False),
    "phi4": ("microsoft/phi-4", False),
    "gemma27b": ("google/gemma-2-27b-it", True),
    "llama70b": ("meta-llama/Llama-3.3-70B-Instruct", True),
    "mistral24b": ("mistralai/Mistral-Small-24B-Instruct-2501", True),
}
NO_SYSTEM_ROLE = {"gemma27b"}

LENIENT = ("You are an expert evaluator for video question answering. "
           "Judge whether a predicted answer is semantically correct given the "
           "ground-truth answer. Consider paraphrases, synonyms, and partial matches "
           "as correct. Respond with ONLY '1' if correct or '0' if incorrect. "
           "Do not explain.")
STRICT = ("You are a strict evaluator for video question answering. Judge whether the "
          "prediction states the SAME specific answer as the ground truth. Synonyms "
          "and paraphrases of the same answer count as correct. Respond '0' if the "
          "prediction is vague, only partially correct, omits the key detail asked "
          "for, or names a different attribute/value than the ground truth. Respond "
          "with ONLY '1' or '0'. Do not explain.")
TEMPLATE = ("Question: {question}\n"
            "Ground Truth: {ground_truth}\n"
            "Prediction: {prediction}\n\n"
            "Is the prediction semantically correct? Answer 1 or 0:")


def load_judge(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id, four_bit = JUDGES[name]
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"device_map": "auto"}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kw["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()

    def ids(s):  # "1" and " 1" tokenise differently across families; accept either
        return sorted({tok.encode(v, add_special_tokens=False)[-1] for v in (s, " " + s)})
    return model, tok, ids("1"), ids("0")


def prompts(name, tok, system, rows):
    out = []
    for q, gt, pr in rows:
        user = TEMPLATE.format(question=q, ground_truth=gt, prediction=pr)
        msgs = ([{"role": "user", "content": system + "\n\n" + user}] if name in NO_SYSTEM_ROLE
                else [{"role": "system", "content": system}, {"role": "user", "content": user}])
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def score_batch(model, tok, texts, one_ids, zero_ids):
    import torch
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        logits = model(**enc).logits[:, -1, :].float()
    one = logits[:, one_ids].max(dim=1).values
    zero = logits[:, zero_ids].max(dim=1).values
    return (one > zero).int().tolist()


def key(judge, rubric, q, gt, pr):
    return hashlib.sha1(f"{judge}|{rubric}|{q}|{gt}|{pr}".encode("utf-8")).hexdigest()[:20]


def summarise(df):
    from stsg.config import QTYPE_WEIGHTS, QTYPES
    parts, num, den = [], 0.0, 0.0
    for qt in QTYPES:
        s = df[df.qtype == qt]
        if len(s):
            parts.append(f"{qt} {100 * s.judge_score.mean():.1f}")
            num += s.judge_score.sum() * QTYPE_WEIGHTS[qt]
            den += len(s) * QTYPE_WEIGHTS[qt]
    return " | ".join(parts) + (f" | weighted {100 * num / den:.2f}" if den else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--judge", choices=list(JUDGES), required=True)
    ap.add_argument("--inputs", nargs="+", required=True, help="CSV paths/globs (relative to CAPSTONE_BASE ok)")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--check_old", action="store_true",
                    help="report agreement with the input's existing judge_score column")
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)

    files = []
    for pat in args.inputs:
        p = pat if Path(pat).is_absolute() else str(B / pat)
        files += sorted(glob.glob(p))
    files = [f for f in files if not Path(f).name.startswith(".")]
    if not files:
        sys.exit(f"no input files match {args.inputs}")
    rubric = "strict" if args.strict else "lenient"
    system = STRICT if args.strict else LENIENT
    od = R.out_dir(B, "judged", args.judge + ("_strict" if args.strict else ""))
    model, tok, one_ids, zero_ids = load_judge(args.judge)
    print(f"judge={args.judge} ids1={one_ids} ids0={zero_ids} rubric={rubric}; {len(files)} files", flush=True)

    for f in files:
        df = pd.read_csv(f)
        if args.limit:
            df = df.head(args.limit).copy()
        for c in ("question", "actual_answer", "generated_answer"):
            df[c] = df[c].fillna("").astype(str)
        stem = Path(f).stem
        if "runs" in Path(f).parts:   # keep backbone in the name: runs/<backbone>/<cond>.csv
            stem = Path(f).parent.name + "__" + stem
        out, ckpt = od / f"{stem}.csv", od / f".{stem}.ckpt.jsonl"
        done = {}
        if ckpt.exists():
            for line in open(ckpt, encoding="utf-8"):
                d = json.loads(line)
                done[d["k"]] = d["s"]
        keys = [key(args.judge, rubric, q, g, p) for q, g, p in
                zip(df.question, df.actual_answer, df.generated_answer)]
        todo = [i for i, k in enumerate(keys) if k not in done]
        print(f"\n>>> {Path(f).name}: {len(df)} rows, {len(todo)} to score", flush=True)
        with open(ckpt, "a", encoding="utf-8") as ck:
            for b in range(0, len(todo), args.batch_size):
                idx = todo[b:b + args.batch_size]
                rows = [(df.question[i], df.actual_answer[i], df.generated_answer[i]) for i in idx]
                # an errored generation is wrong by definition; don't spend judge time on it
                sc = score_batch(model, tok, prompts(args.judge, tok, system, rows), one_ids, zero_ids)
                for i, s in zip(idx, sc):
                    if df.generated_answer[i].startswith("ERROR"):
                        s = 0
                    done[keys[i]] = s
                    ck.write(json.dumps({"k": keys[i], "s": s}) + "\n")
                ck.flush()
                if (b // args.batch_size) % 25 == 0:
                    print(f"    {b + len(idx)}/{len(todo)}", flush=True)
        old = df["judge_score"].copy() if "judge_score" in df.columns else None
        df["judge_score"] = [done[k] for k in keys]
        df["judge"] = args.judge
        df["rubric"] = rubric
        df.to_csv(out, index=False)
        print(f"    {summarise(df)}  -> {out}", flush=True)
        if args.check_old and old is not None:
            agree = (old.astype(int).values == df.judge_score.values).mean()
            print(f"    agreement with existing judge_score column: {100 * agree:.2f}%", flush=True)


if __name__ == "__main__":
    main()
