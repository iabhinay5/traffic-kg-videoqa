"""
rejudge_all.py — Re-judge ALL results in a single, consistent pass.

Fixes the ~8pp cross-session judge variability by scoring every result file
with the SAME judge model, SAME prompt, and temperature=0.

Key features:
  * Checkpoint / resume  — progress is saved after every row to a .ckpt.jsonl
    sidecar. If the run crashes or hits a rate limit, just run it again and it
    resumes exactly where it stopped (no re-spending tokens).
  * --strict             — swaps in a stricter judge prompt (does NOT count
    vague / partial matches as correct). Use for a robustness check.
  * Per-category + weighted/unweighted breakdown for the overall file.

Usage:
  export GROQ_API_KEY=gsk_...            # (PowerShell: $env:GROQ_API_KEY="gsk_...")
  python scripts/stage1/rejudge_all.py                     # full run, lenient judge
  python scripts/stage1/rejudge_all.py --strict            # robustness run, strict judge
  python scripts/stage1/rejudge_all.py --limit 20          # smoke test (first 20 rows/file)
  python scripts/stage1/rejudge_all.py --files overall     # only the overall file
  python scripts/stage1/rejudge_all.py --model llama-3.1-8b-instant   # cheaper/faster judge

Output (lenient run):
  results/sync_for_report/overall_rejudged.csv
  results/sync_for_report/ablation_FT_rejudged.csv
  results/sync_for_report/ablation_rejudged.csv
  results/sync_for_report/rejudge_summary.txt
(strict run appends "_strict" before .csv)

Cost note: ~7,300 rows x ~200 tokens ~= 1.4M tokens. On llama-3.3-70b that is
well under $1 on Groq's paid tier. Free tier daily limits will force a split
across days — the checkpoint makes that painless.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

import pandas as pd
from groq import Groq

# ── Config ────────────────────────────────────────────────
RESULTS_DIR = Path("results/sync_for_report")

# Complexity weights from the UDVideoQA taxonomy (used for weighted overall).
QTYPE_WEIGHTS = {"BU": 1.0, "Atr": 1.2, "ER": 1.3, "RR": 1.3, "CI": 1.5}

FILES = {
    "overall":     "overall_judged.csv",
    "ablation_FT": "ablation_FT_judged.csv",
    "ablation_ZS": "ablation_judged.csv",
}

# Lenient judge (matches the original project prompt — reproduces prior numbers).
JUDGE_SYSTEM_LENIENT = (
    "You are an expert evaluator for video question answering. "
    "Your task is to judge whether a predicted answer is semantically "
    "correct given the ground-truth answer. "
    "Respond with ONLY '1' if the prediction is correct or '0' if incorrect. "
    "Consider paraphrases, synonyms, and partial matches as correct. "
    "Do not explain your reasoning."
)

# Strict judge (robustness check — no vague / partial credit).
JUDGE_SYSTEM_STRICT = (
    "You are a strict evaluator for video question answering. "
    "Judge whether the prediction states the SAME specific answer as the "
    "ground truth. Synonyms and paraphrases of the same answer count as "
    "correct. Respond '0' if the prediction is vague, only partially correct, "
    "omits the key detail asked for, or names a different attribute/value than "
    "the ground truth. Respond with ONLY '1' or '0'. Do not explain."
)

JUDGE_TEMPLATE = (
    "Question: {question}\n"
    "Ground Truth: {ground_truth}\n"
    "Prediction: {prediction}\n\n"
    "Is the prediction semantically correct? Answer 1 or 0:"
)


def judge_one(client, model, system_prompt, question, ground_truth, prediction,
              retries: int = 6) -> int:
    """Call the judge; return 0/1. Exponential backoff on rate limits."""
    prompt = JUDGE_TEMPLATE.format(
        question=question, ground_truth=ground_truth, prediction=prediction)
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0,
                max_tokens=2,
            )
            raw = resp.choices[0].message.content.strip()
            return 1 if raw.startswith("1") else 0
        except Exception as e:
            msg = str(e).lower()
            is_rate = "rate" in msg or "429" in msg or "quota" in msg or "limit" in msg
            if is_rate and attempt < retries - 1:
                wait = min(90, 15 * (attempt + 1))
                print(f"    rate/limit hit (attempt {attempt+1}) — waiting {wait}s...",
                      flush=True)
                time.sleep(wait)
            elif attempt < retries - 1:
                print(f"    transient error: {e} — retrying in 5s...", flush=True)
                time.sleep(5)
            else:
                # Give up on this row; signal caller NOT to checkpoint it.
                print(f"    FAILED after {retries} tries: {e}", flush=True)
                raise
    raise RuntimeError("unreachable")


def load_checkpoint(ckpt_path: Path) -> dict:
    done = {}
    if ckpt_path.exists():
        with open(ckpt_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[int(rec["i"])] = int(rec["score"])
                except Exception:
                    pass
    return done


def rejudge_file(client, model, system_prompt, in_path: Path, out_path: Path,
                 ckpt_path: Path, sleep_s: float, limit: int | None):
    df = pd.read_csv(in_path)
    if limit:
        df = df.head(limit).copy()
    n = len(df)
    done = load_checkpoint(ckpt_path)
    print(f"\n>>> {in_path.name}: {n} rows "
          f"({len(done)} already checkpointed) -> {out_path.name}", flush=True)

    ckpt_f = open(ckpt_path, "a", encoding="utf-8")
    scores = [None] * n
    for k, v in done.items():
        if k < n:
            scores[k] = v

    for i, row in enumerate(df.itertuples(index=False)):
        if scores[i] is not None:
            continue
        s = judge_one(client, model, system_prompt,
                      str(row.question), str(row.actual_answer),
                      str(row.generated_answer))
        scores[i] = s
        ckpt_f.write(json.dumps({"i": i, "score": s}) + "\n")
        ckpt_f.flush()
        time.sleep(sleep_s)
        if (i + 1) % 25 == 0:
            filled = [x for x in scores if x is not None]
            print(f"    [{i+1}/{n}] running acc: "
                  f"{100*sum(filled)/len(filled):.1f}%", flush=True)

    ckpt_f.close()
    df["judge_score"] = scores
    df.to_csv(out_path, index=False)
    acc = 100 * sum(scores) / len(scores)
    print(f"    DONE {out_path.name}: {sum(scores)}/{n} = {acc:.2f}%", flush=True)
    return df


def summarize_overall(df: pd.DataFrame) -> str:
    lines = ["Per-category (overall file):"]
    num = den = tot_c = tot_n = 0
    for qt in ["BU", "Atr", "ER", "RR", "CI"]:
        sub = df[df["qtype"] == qt]
        if len(sub) == 0:
            continue
        c, nn = int(sub["judge_score"].sum()), len(sub)
        w = QTYPE_WEIGHTS[qt]
        lines.append(f"  {qt:4s}: {c}/{nn} = {100*c/nn:5.1f}%  (w={w})")
        num += c * w; den += nn * w; tot_c += c; tot_n += nn
    lines.append(f"  Weighted overall   = {100*num/den:.2f}%")
    lines.append(f"  Unweighted overall = {100*tot_c/tot_n:.2f}%  ({tot_c}/{tot_n})")
    return "\n".join(lines)


def summarize_conditions(df: pd.DataFrame) -> str:
    g = (df.groupby("condition")
           .agg(correct=("judge_score", "sum"), total=("judge_score", "count")))
    g["acc"] = 100 * g["correct"] / g["total"]
    return g.to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-3.3-70b-versatile")
    ap.add_argument("--strict", action="store_true",
                    help="use the strict judge prompt (robustness check)")
    ap.add_argument("--sleep", type=float, default=0.3,
                    help="seconds between calls (raise if you hit RPM limits)")
    ap.add_argument("--limit", type=int, default=None,
                    help="only judge first N rows per file (smoke test)")
    ap.add_argument("--files", nargs="*", choices=list(FILES.keys()),
                    default=list(FILES.keys()))
    args = ap.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("ERROR: set GROQ_API_KEY first "
                 "(PowerShell: $env:GROQ_API_KEY=\"gsk_...\")")

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    system_prompt = JUDGE_SYSTEM_STRICT if args.strict else JUDGE_SYSTEM_LENIENT
    tag = "_strict" if args.strict else ""
    mode = "STRICT" if args.strict else "LENIENT"
    print(f"Judge model : {args.model}\nMode        : {mode}\n"
          f"Temperature : 0\nFiles       : {args.files}", flush=True)

    results = {}
    for key in args.files:
        in_path   = RESULTS_DIR / FILES[key]
        out_path  = RESULTS_DIR / f"{key}_rejudged{tag}.csv"
        ckpt_path = RESULTS_DIR / f".{key}{tag}.ckpt.jsonl"
        results[key] = rejudge_file(client, args.model, system_prompt,
                                    in_path, out_path, ckpt_path,
                                    args.sleep, args.limit)

    # ── Summary ──────────────────────────────────────────
    out = [f"=== RE-JUDGE SUMMARY ===",
           f"Judge model : {args.model}",
           f"Mode        : {mode}",
           f"Temperature : 0", ""]
    if "overall" in results:
        out.append(summarize_overall(results["overall"]) + "\n")
    if "ablation_FT" in results:
        out.append("Ablation (Fine-Tuned backbone):")
        out.append(summarize_conditions(results["ablation_FT"]) + "\n")
    if "ablation_ZS" in results:
        out.append("Ablation (Zero-Shot backbone):")
        out.append(summarize_conditions(results["ablation_ZS"]) + "\n")
    summary = "\n".join(out)

    summ_path = RESULTS_DIR / f"rejudge_summary{tag}.txt"
    summ_path.write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"\nSummary written to {summ_path}")
    print("Use the *_rejudged.csv files as the final report numbers.")


if __name__ == "__main__":
    main()
