"""
run_baseline_overall.py — Generate the NO-KG baseline answers on the FULL overall
set (all 5 question types, ~4058 Qs), so we can build a clean SAME-JUDGE
comparison: Qwen2.5-VL-3B (no KG) vs Qwen2.5-VL-3B + KG, all categories.

Reuses the EXACT proven inference path from src/kg/graphrag_eval_v3.py
(same base model, same FT adapter, same video message + process_vision_info,
same generate settings) — but with NO KG injected, over the whole overall set.

Robust for an unattended overnight run:
  * Checkpoint/resume — appends to the output CSV after every row; on restart it
    skips question_ids already written. Re-run the same command to resume.
  * Per-row try/except — a single bad video writes an ERROR row and continues
    instead of killing the whole job.

SERVER usage (inside tmux, so it survives disconnect):
  conda activate capstone
  export CUDA_VISIBLE_DEVICES=0          # GPU 0 (RTX 3090, 24GB) is free; 3B fits
  export HF_HOME=/path/to/data_root/hf_cache
  cd /path/to/data_root
  # smoke test (5 Qs):
  python scripts/stage1/run_baseline_overall.py --limit 5
  # full overnight run:
  python scripts/stage1/run_baseline_overall.py

Output: results/sync_for_report/overall_baseline_noKG_answers.csv
  columns: question_id, video_file_path, set, qtype, question,
           generated_answer, actual_answer
  (schema chosen so it can be judged later by the same deterministic judge.)
"""

import argparse
import csv
import os
import sys
import traceback
from pathlib import Path

import torch

# Real server path (override with --base_dir or env CAPSTONE_BASE if needed).
BASE_DIR   = Path(os.environ.get("CAPSTONE_BASE",
                                 "/path/to/data_root"))
DATA_DIR   = BASE_DIR / "data" / "videos"
BASE_MODEL = str(BASE_DIR / "models" / "base_model")
FT_ADAPTER = str(BASE_DIR / "models" / "baseline_adapter")


def find_video_path(set_name, clip_name):
    """Identical resolver to graphrag_eval_v3.py: clip_NNN.mp4 -> _blurred.mp4."""
    for p in DATA_DIR.rglob(clip_name.replace(".mp4", "_blurred.mp4")):
        if set_name in str(p):
            return str(p)
    for p in DATA_DIR.rglob(clip_name):
        if set_name in str(p):
            return str(p)
    return None


def main():
    global BASE_DIR, DATA_DIR, BASE_MODEL, FT_ADAPTER
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",
                    default=str(BASE_DIR / "results" / "sync_for_report" / "overall_judged.csv"))
    ap.add_argument("--output",
                    default=str(BASE_DIR / "results" / "sync_for_report" / "overall_baseline_noKG_answers.csv"))
    ap.add_argument("--zero_shot", action="store_true",
                    help="skip the FT adapter (pure zero-shot). Default: use FT "
                         "adapter to match the full-KG overall run.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--base_dir", default=None,
                    help="override BASE_DIR if the project lives elsewhere")
    args = ap.parse_args()

    if args.base_dir:
        BASE_DIR = Path(args.base_dir)
        DATA_DIR = BASE_DIR / "data" / "videos"
        BASE_MODEL = str(BASE_DIR / "models" / "base_model")
        FT_ADAPTER = str(BASE_DIR / "models" / "baseline_adapter")

    in_path, out_path = Path(args.input), Path(args.output)
    if not in_path.exists():
        sys.exit(f"ERROR: input not found: {in_path}")

    rows = list(csv.DictReader(open(in_path, encoding="utf-8")))
    if args.limit:
        rows = rows[:args.limit]
    print(f"Loaded {len(rows)} questions from {in_path.name}", flush=True)

    # Resume: collect already-written question_ids from an existing output.
    done_ids = set()
    out_exists = out_path.exists()
    if out_exists:
        for r in csv.DictReader(open(out_path, encoding="utf-8")):
            done_ids.add(r.get("question_id", ""))
        print(f"Resuming — {len(done_ids)} rows already done.", flush=True)

    # ── Load model (identical to graphrag_eval_v3.py) ────────────────────────
    print(f"Loading base model: {BASE_MODEL}  (zero_shot={args.zero_shot})", flush=True)
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    if not args.zero_shot:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, FT_ADAPTER)
        print("FT adapter loaded.", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL, trust_remote_code=True,
        min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
    model.eval()
    from qwen_vl_utils import process_vision_info

    fieldnames = ["question_id", "video_file_path", "set", "qtype",
                  "question", "generated_answer", "actual_answer"]
    fout = open(out_path, "a" if out_exists else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fout, fieldnames=fieldnames)
    if not out_exists:
        writer.writeheader()
        fout.flush()

    n_done = 0
    for i, r in enumerate(rows):
        qid = r.get("question_id", "")
        if qid in done_ids:
            continue
        set_name  = r.get("set", "")
        clip_name = Path(r.get("video_file_path", "")).name
        question  = r.get("question", "")
        actual    = r.get("actual_answer", "")
        try:
            vp = find_video_path(set_name, clip_name) or ""
            messages = [{"role": "user", "content": [
                {"type": "video", "video": vp, "fps": 1.0},
                {"type": "text", "text": question}]}]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            img_in, vid_in = process_vision_info(messages)
            inputs = processor(text=[text], images=img_in, videos=vid_in,
                               return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            ans = processor.decode(out[0][inputs.input_ids.shape[1]:],
                                   skip_special_tokens=True).strip()
        except Exception as e:
            ans = f"ERROR: {e}"
            print(f"  row {i} ({qid}) failed: {e}", flush=True)
            traceback.print_exc()

        writer.writerow({
            "question_id": qid, "video_file_path": r.get("video_file_path", ""),
            "set": set_name, "qtype": r.get("qtype", ""), "question": question,
            "generated_answer": ans, "actual_answer": actual})
        fout.flush()
        n_done += 1
        if n_done % 25 == 0:
            print(f"  [{n_done} new / {len(rows)} total] last qtype={r.get('qtype','')}",
                  flush=True)

    fout.close()
    print(f"DONE. Wrote {n_done} new rows to {out_path}", flush=True)


if __name__ == "__main__":
    main()
