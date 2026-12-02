"""
run_kg_overall.py — router-aware +KG inference over the FULL overall set
(all 5 qtypes, ~4,058 Qs), for the CODS router re-run.

No committed script in this repo produced the ORIGINAL full-dataset +KG run
(results/sync_for_report/overall_judged.csv predates every script here).
This script reproduces that methodology from first principles, reusing
already-proven pieces:
  - KG construction: build_clip_kg_v3() from graphrag_eval_v3.py (same
    pixel + YOLO pipeline, same per-set ROI table). Reuses the EXISTING
    results/kg_cache_v3/ cache — every clip should already be cached from
    the original run, so this pays for VLM inference only, not KG rebuilding.
  - Inference path: identical to run_baseline_overall.py (same model load,
    same message format). generate() now pins do_sample=False explicitly.
    Note: relying on the library default is NOT sufficient here — the model
    ships a generation_config with sampling enabled, so earlier runs of this
    pipeline were not bit-reproducible. See the noise floor reported in the
    paper (Section "Evaluation Reproducibility").
  - Question list: defaults to reading question_id/set/qtype/question/
    actual_answer/video_file_path straight from overall_judged.csv, so the
    router re-run covers the EXACT SAME 4,058 questions in the EXACT SAME
    order as the original — required for the paired McNemar comparison in
    scripts/stage1/stats_analysis.py to be valid.
  - Routing: build_kg_prompt(G, question, route=...) from kg_prompt.py.
    --route none reproduces the original methodology (useful as a
    reproduce-before-improve sanity check); --route oracle / predicted are
    the two new conditions for the paper.

Output goes to results/router_experiment/ — a NEW directory, per the rule
to never overwrite results/sync_for_report/.

SERVER usage (inside tmux):
  conda activate capstone
  export CUDA_VISIBLE_DEVICES=6
  export CAPSTONE_BASE=/path/to/data/root
  export HF_HOME=$CAPSTONE_BASE/hf_cache
  cd $CAPSTONE_BASE

  # 1. Sanity check first (Rule 2: reproduce before you improve) — small
  #    sample, route=none, should closely match the original per-row answers
  #    modulo any nondeterminism in KG cache misses:
  python scripts/stage1/run_kg_overall.py --route none --limit 20 \\
      --output results/router_experiment/sanity_route-none.csv

  # 2. Full router re-run (the actual paper conditions):
  python scripts/stage1/run_kg_overall.py --route oracle \\
      --output results/router_experiment/overall_kg_route-oracle.csv
  python scripts/stage1/run_kg_overall.py --route predicted \\
      --output results/router_experiment/overall_kg_route-predicted.csv

Then judge both with the SAME deterministic local judge used for every other
number in the paper (never Groq):
  python scripts/stage1/local_judge_rejudge.py --bf16 --model Qwen/Qwen2.5-14B-Instruct \\
      --results_dir results/router_experiment
"""

import argparse
import csv
import os
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "kg"))
from kg_prompt import build_kg_prompt, predicted_route, oracle_route  # noqa: E402

# NOTE: graphrag_eval_v3.py's own BASE_DIR is a placeholder ("/path/to/your/data")
# in this repo. We override it via --base_dir / CAPSTONE_BASE *before* importing,
# so build_clip_kg_v3()'s internal CACHE_DIR / DATA_DIR resolve correctly and hit
# the existing kg_cache_v3/ (no need to rebuild KGs from scratch).
_env_base = os.environ.get("CAPSTONE_BASE")
if "--base_dir" in sys.argv:
    _idx = sys.argv.index("--base_dir")
    _env_base = sys.argv[_idx + 1]
if _env_base:
    import graphrag_eval_v3 as _v3mod  # noqa: E402
    _v3mod.BASE_DIR = Path(_env_base)
    _v3mod.DATA_DIR = _v3mod.BASE_DIR / "data" / "videos"
    _v3mod.CACHE_DIR = _v3mod.BASE_DIR / "results" / "kg_cache_v3"
    _v3mod.EVAL_DIR = _v3mod.BASE_DIR / "results" / "eval"
    _v3mod.BASE_MODEL = str(_v3mod.BASE_DIR / "models" / "base_model")
    _v3mod.FT_ADAPTER = str(_v3mod.BASE_DIR / "models" / "baseline_adapter")

from graphrag_eval_v3 import (  # noqa: E402
    build_clip_kg_v3, find_video_path, load_kg, save_kg, BASE_DIR as V3_BASE_DIR,
)

BASE_DIR = V3_BASE_DIR
BASE_MODEL = str(BASE_DIR / "models" / "base_model")
FT_ADAPTER = str(BASE_DIR / "models" / "baseline_adapter")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",
                    default=str(BASE_DIR / "results" / "sync_for_report" / "overall_judged.csv"),
                    help="Question list source — defaults to the ORIGINAL +KG run's own output, "
                         "so this re-run covers the identical 4,058 questions in the identical "
                         "order (needed for paired McNemar).")
    ap.add_argument("--output", required=True,
                    help="Must be under results/router_experiment/ or another NEW directory — "
                         "never results/sync_for_report/.")
    ap.add_argument("--route", choices=["none", "oracle", "predicted"], required=True)
    ap.add_argument("--zero_shot", action="store_true", help="skip FT adapter")
    ap.add_argument("--limit", type=int, default=None,
                    help="Take the first N rows. NOTE: --input is grouped by qtype in one "
                         "contiguous block per category (Atr, then BU, then ER, then RR, then "
                         "CI) — a small --limit only exercises Atr. Use --sample_per_qtype for "
                         "a smoke test that actually covers the router's restricted categories.")
    ap.add_argument("--sample_per_qtype", type=int, default=None,
                    help="Take the first N rows of EACH qtype instead of a plain head-slice — "
                         "use this for smoke tests so Atr/ER (routed) and BU/RR/CI (unrestricted) "
                         "are all exercised. Overrides --limit.")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--base_dir", default=None,
                    help="Real data root (also settable via CAPSTONE_BASE env var). "
                         "Must be given — graphrag_eval_v3.py's own BASE_DIR is a placeholder.")
    args = ap.parse_args()

    if "sync_for_report" in str(Path(args.output).resolve()):
        sys.exit("REFUSING: --output points into results/sync_for_report/ — that directory "
                 "backs the submitted paper's numbers and must never be overwritten. "
                 "Use results/router_experiment/ instead.")

    in_path, out_path = Path(args.input), Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not in_path.exists():
        sys.exit(f"ERROR: input not found: {in_path}")

    rows = list(csv.DictReader(open(in_path, encoding="utf-8")))
    if args.sample_per_qtype:
        from collections import defaultdict
        by_qt = defaultdict(list)
        for r in rows:
            by_qt[r.get("qtype", "")].append(r)
        rows = [r for qt in sorted(by_qt) for r in by_qt[qt][:args.sample_per_qtype]]
    elif args.limit:
        rows = rows[:args.limit]
    print(f"Loaded {len(rows)} questions from {in_path.name}  route={args.route}", flush=True)

    done_ids = set()
    out_exists = out_path.exists()
    if out_exists:
        for r in csv.DictReader(open(out_path, encoding="utf-8")):
            done_ids.add(r.get("question_id", ""))
        print(f"Resuming — {len(done_ids)} rows already done.", flush=True)

    print(f"Loading base model: {BASE_MODEL}  (zero_shot={args.zero_shot})", flush=True)
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    if not args.zero_shot:
        model = PeftModel.from_pretrained(model, FT_ADAPTER)
        print("FT adapter loaded.", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL, trust_remote_code=True,
        min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
    model.eval()
    from qwen_vl_utils import process_vision_info

    fieldnames = ["question_id", "video_file_path", "set", "qtype", "question",
                  "generated_answer", "actual_answer", "route", "predicted_qtype",
                  "kg_hint_used"]
    fout = open(out_path, "a" if out_exists else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fout, fieldnames=fieldnames)
    if not out_exists:
        writer.writeheader()
        fout.flush()

    kg_cache = {}
    n_done = 0
    for i, r in enumerate(rows):
        qid = r.get("question_id", "")
        if qid in done_ids:
            continue
        set_name = r.get("set", "")
        clip_name = Path(r.get("video_file_path", "")).name
        question = r.get("question", "")
        actual = r.get("actual_answer", "")
        qtype = r.get("qtype", "")

        try:
            clip_key = f"{set_name}/{clip_name}"
            G = kg_cache.get(clip_key)
            if G is None:
                G = load_kg(clip_key)
                if G is None:
                    vp = find_video_path(set_name, clip_name)
                    G = build_clip_kg_v3(vp, set_name=set_name) if vp else None
                    if G is not None:
                        save_kg(G, clip_key)
                kg_cache[clip_key] = G

            if args.route == "oracle":
                route = oracle_route(qtype)
            elif args.route == "predicted":
                route = predicted_route(question)
            else:
                route = None
            pred_qt = predicted_route(question) or ""

            kg_hint = build_kg_prompt(G, question, route=route) if G is not None else None
            text_prompt = f"{kg_hint}\n\nQuestion: {question}" if kg_hint else question

            vp = find_video_path(set_name, clip_name) or ""
            messages = [{"role": "user", "content": [
                {"type": "video", "video": vp, "fps": 1.0},
                {"type": "text", "text": text_prompt}]}]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            img_in, vid_in = process_vision_info(messages)
            inputs = processor(text=[text], images=img_in, videos=vid_in,
                               return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            ans = processor.decode(out[0][inputs.input_ids.shape[1]:],
                                   skip_special_tokens=True).strip()
        except Exception as e:
            ans = f"ERROR: {e}"
            pred_qt = ""
            kg_hint = None
            print(f"  row {i} ({qid}) failed: {e}", flush=True)
            traceback.print_exc()

        writer.writerow({
            "question_id": qid, "video_file_path": r.get("video_file_path", ""),
            "set": set_name, "qtype": qtype, "question": question,
            "generated_answer": ans, "actual_answer": actual,
            "route": args.route, "predicted_qtype": pred_qt,
            "kg_hint_used": kg_hint is not None,
        })
        fout.flush()
        n_done += 1
        if n_done % 25 == 0:
            print(f"  [{n_done} new / {len(rows)} total] last qtype={qtype}", flush=True)

    fout.close()
    print(f"DONE. Wrote {n_done} new rows to {out_path}", flush=True)


if __name__ == "__main__":
    main()
