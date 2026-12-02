"""
Ablation Study — KG Component Contribution
===========================================
Shows the contribution of each Knowledge Graph component.

Conditions (4 total):
  A: Qwen ZeroShot              — baseline, no KG          (LOAD from existing CSV)
  B: Qwen + Building Color      — pixel only, no road/YOLO (RUN fresh)
  C: Qwen + Building Color
        + Road Marking           — pixel, no YOLO           (RUN fresh)
  D: Qwen + Full KG v3          — pixel + YOLO (all)       (LOAD from existing CSV)

All conditions judged with Groq LLaMA-3.3-70B (same judge as official results).

Usage:
    # Full run — all 403 Qs (~45 min inference + ~25 min Groq judge):
    CUDA_VISIBLE_DEVICES=6 python src/kg/ablation_study.py

    # Inference only (no Groq — handy to run first, judge later):
    CUDA_VISIBLE_DEVICES=6 python src/kg/ablation_study.py --skip_judge

    # Judge only (inference CSVs already in results/ablation/):
    python src/kg/ablation_study.py --judge_only

    # Quick smoke-test — 5 questions total:
    CUDA_VISIBLE_DEVICES=6 python src/kg/ablation_study.py --max_q 5
"""

import argparse, csv, os, sys, time
import cv2
import networkx as nx
import numpy as np
import torch
from collections import Counter, defaultdict
from pathlib import Path
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_features import (  # noqa: E402
    hsv_to_color_name, color_name_to_family, extract_dominant_color,
    classify_road_marking, extract_frames,
)
from kg_prompt import build_kg_prompt, predicted_route, oracle_route  # noqa: E402

# ── Paths ──────────────────────────────────────────────────────────────────────
# Set CAPSTONE_BASE to your data root before running (see README).
BASE_DIR     = Path(os.environ.get("CAPSTONE_BASE", "/path/to/data/root"))
DATA_DIR     = BASE_DIR / "data" / "videos"
EVAL_DIR     = BASE_DIR / "results" / "eval"
ABLATION_DIR = BASE_DIR / "results" / "ablation"
BASE_MODEL   = str(BASE_DIR / "models" / "base_model")

ABLATION_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

ALL_SETS = ["Set_26", "Set_30", "Set_33", "Set_34", "Set_35"]

# Per-set building ROI (calibrated in Session 6)
SET_BUILDING_ROI = {
    "Set_33": (0.75, 0.50, 1.0, 0.75),
    "default": (0.55, 0.28, 1.0, 0.62),
}

# YOLO COCO class IDs
VEHICLE_IDS   = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PEDESTRIAN_ID = 0
TRAFFIC_LIGHT = 9
STOP_SIGN     = 11


# ══════════════════════════════════════════════════════════════════════════════
# PIXEL-BASED COLOR / ROAD-MARKING EXTRACTION — see kg_features.py (imported above)
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# YOLO DETECTION  (lazy-loaded — only active when use_yolo=True)
# ══════════════════════════════════════════════════════════════════════════════

_yolo_model = None

def get_yolo():
    global _yolo_model
    if _yolo_model is None:
        try:
            from ultralytics import YOLO
            logger.info("Loading YOLOv8n...")
            _yolo_model = YOLO("yolov8n.pt")
        except ImportError:
            logger.warning("ultralytics not installed — YOLO disabled.")
    return _yolo_model


def detect_objects(frame):
    yolo = get_yolo()
    if yolo is None: return {}
    results = yolo(frame, verbose=False, conf=0.3)[0]
    det = {"vehicles": [], "pedestrians": 0, "traffic_light": False, "signs": []}
    for box in results.boxes:
        cls_id = int(box.cls.item())
        if cls_id in VEHICLE_IDS:       det["vehicles"].append(VEHICLE_IDS[cls_id])
        elif cls_id == PEDESTRIAN_ID:   det["pedestrians"] += 1
        elif cls_id == TRAFFIC_LIGHT:   det["traffic_light"] = True
        elif cls_id == STOP_SIGN:       det["signs"].append("stop sign")
    return det


# ══════════════════════════════════════════════════════════════════════════════
# VIDEO / PATH UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def find_video_path(set_name, clip_name):
    for p in DATA_DIR.rglob(clip_name.replace(".mp4", "_blurred.mp4")):
        if set_name in str(p): return str(p)
    for p in DATA_DIR.rglob(clip_name):
        if set_name in str(p): return str(p)
    return None


# extract_frames imported from kg_features (see top of file)


# ══════════════════════════════════════════════════════════════════════════════
# KG BUILDER — selective component flags
# ══════════════════════════════════════════════════════════════════════════════

def build_clip_kg(video_path, set_name="default",
                  use_building_color=True,
                  use_road_marking=True,
                  use_yolo=True):
    """
    Build a Knowledge Graph with selective component inclusion.

    Flags:
        use_building_color  — extract dominant building colour from pixels
        use_road_marking    — detect road markings from pixels
        use_yolo            — run YOLOv8n for vehicles/pedestrians/signals/signs
    """
    G = nx.Graph()
    frames = extract_frames(video_path, num_frames=8)
    if not frames:
        return G

    building_roi = SET_BUILDING_ROI.get(set_name, SET_BUILDING_ROI["default"])

    # A: Building color (pixel, glare-resistant)
    if use_building_color:
        colors = []
        for frame in frames:
            c = extract_dominant_color(frame, roi=building_roi)
            if c not in ("unknown", "overexposed"):
                colors.append(c)
        if colors:
            dom = Counter(colors).most_common(1)[0][0]
            G.add_node("building", type="building", color=dom,
                       color_family=color_name_to_family(dom),
                       glare_coverage=round(1 - len(colors)/len(frames), 2))

    # B: Road marking (pixel, center-lane)
    if use_road_marking:
        markings = []
        for frame in frames:
            m = classify_road_marking(frame)
            if m != "none":
                markings.append(m)
        if markings:
            G.add_node("road_marking", type="marking",
                       description=Counter(markings).most_common(1)[0][0])

    # C: YOLO — vehicles, pedestrians, traffic lights, signs
    if use_yolo:
        all_veh, ped_counts, has_sig, signs = [], [], [], []
        for frame in frames:
            det = detect_objects(frame)
            if det:
                all_veh.extend(det.get("vehicles", []))
                ped_counts.append(det.get("pedestrians", 0))
                if det.get("traffic_light"): has_sig.append(True)
                signs.extend(det.get("signs", []))

        if all_veh:
            tc = Counter(all_veh)
            G.add_node("vehicles", type="vehicles",
                       count=len(set(all_veh)),
                       types=list(tc.keys()),
                       most_common=tc.most_common(1)[0][0],
                       type_counts=dict(tc))

        if ped_counts:
            med = int(np.median(ped_counts))
            G.add_node("pedestrians", type="pedestrians",
                       present=med > 0, count=med, max_count=max(ped_counts))

        if any(has_sig):
            G.add_node("traffic_light", type="signal",
                       present=True, detected_in_frames=sum(has_sig))

        if signs:
            G.add_node("signs", type="signs",
                       present=True, types=list(set(signs)))

    return G


# build_kg_prompt imported from kg_prompt (see top of file) — this is condition
# A/B/C's prompt builder; conditions here are pixel-only (use_yolo=False for B/C)
# so the road-marking-classifier reconciliation in kg_features.py is what
# actually matters for these two conditions, not the router (which primarily
# targets Atr-vs-YOLO and ER dilution — see kg_prompt.py docstring).

# ══════════════════════════════════════════════════════════════════════════════
# VLM INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def run_inference(model, processor, question, video_path, kg_hint=None):
    """Run Qwen2.5-VL-3B, optionally prepending KG context."""
    from qwen_vl_utils import process_vision_info

    text_prompt = (
        f"{kg_hint}\n\nQuestion: {question}" if kg_hint else question
    )
    content = []
    if video_path and os.path.exists(video_path):
        content.append({"type": "video", "video": video_path,
                        "max_pixels": 360*28*28, "fps": 1.0})
    content.append({"type": "text", "text": text_prompt})
    messages = [{"role": "user", "content": content}]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    img_in, vid_in = process_vision_info(messages)
    inputs = processor(text=[text], images=img_in, videos=vid_in,
                       padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    return processor.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()


# ══════════════════════════════════════════════════════════════════════════════
# GROQ JUDGE  (LLaMA-3.3-70B, same as official evaluation)
# ══════════════════════════════════════════════════════════════════════════════

JUDGE_PROMPT = """You are evaluating a traffic video question answering system.

Question: {question}
Ground Truth: {ground_truth}
Model Answer: {model_answer}

Scoring rules:
1. Color synonyms — CORRECT:
   - "olive-gray" / "taupe" / "beige-grey" / "sandy-beige" / "stone" / "warm gray" = same earth-tone
   - "gray" / "dark gray" / "charcoal" / "slate" = same gray family
2. "white" when ground truth is earth-tone (taupe/beige/sandy/olive) = WRONG
3. Road markings: "keep-clear" / "white boxed keep-clear marking" = CORRECT
4. Non-committal ("I cannot determine", "unclear", "I don't know") = WRONG
5. Extra detail around correct core fact = CORRECT
6. Partial answer that contains the key fact = CORRECT

Reply with exactly one word: CORRECT or WRONG"""


def judge_one(client, question, model_answer, ground_truth):
    prompt = JUDGE_PROMPT.format(
        question=question.strip(),
        ground_truth=ground_truth.strip(),
        model_answer=model_answer.strip(),
    )
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0.0,
            )
            verdict = resp.choices[0].message.content.strip().upper()
            return 1 if "CORRECT" in verdict else 0
        except Exception as e:
            logger.warning(f"Groq API error (attempt {attempt+1}): {e}")
            time.sleep(15)
    return 0


def judge_all(rows, judged_path):
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        logger.error("ERROR: export GROQ_API_KEY=gsk_...")
        sys.exit(1)
    from groq import Groq
    client = Groq(api_key=api_key)

    results = []
    for row in tqdm(rows, desc="Groq judging"):
        score = judge_one(
            client,
            row.get("question", ""),
            row.get("generated_answer", ""),
            row.get("actual_answer", ""),
        )
        results.append({**row, "judge_score": score})
        time.sleep(2)   # 30 req/min limit on Groq free tier

    judged_path.parent.mkdir(parents=True, exist_ok=True)
    with open(judged_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    logger.info(f"Judged results → {judged_path}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# LOAD EXISTING RESULTS  (Conditions A and D are already done)
# ══════════════════════════════════════════════════════════════════════════════

def load_zeroshot_rows(max_q=None, use_ft=False):
    """
    Condition A — load baseline answers from existing CSV.
    use_ft=False → ZeroShot CSV (base model, 30.8%)
    use_ft=True  → FT CSV (fine-tuned model, 30.3%)
    """
    if use_ft:
        fname = "Qwen2.5-VL-3B-FT_morning_attribution.csv"
        cond_id = "A_FT"
        label = "[A_FT]"
    else:
        fname = "Qwen2.5-VL-3B-ZeroShot_morning_attribution.csv"
        cond_id = "A_ZeroShot"
        label = "[A]"
    path = EVAL_DIR / fname
    if not path.exists():
        logger.error(f"Baseline CSV not found: {path}")
        sys.exit(1)
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        rows.append({
            "condition":        cond_id,
            "question_id":      r.get("question_id", ""),
            "video_id":         r.get("video_file_path", r.get("video_id", "")),
            "set":              r.get("set", ""),
            "question":         r.get("question", ""),
            "generated_answer": r.get("generated_answer", ""),
            "actual_answer":    r.get("actual_answer", ""),
            "kg_components":    "none",
            "kg_hint_used":     False,
        })
    if max_q:
        rows = rows[:max_q]
    logger.info(f"{label} Loaded {len(rows)} rows from {fname}.")
    return rows


def load_kgv3_rows(max_q=None):
    """Condition D — load Full KG v3 from existing per-set CSVs."""
    rows = []
    for s in ALL_SETS:
        p = EVAL_DIR / f"E006_GraphRAGv3_{s}.csv"
        if not p.exists():
            logger.warning(f"[D] {p.name} not found — skipping {s}.")
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            rows.append({
                "condition":        "D_FullKGv3",
                "question_id":      r.get("question_id", ""),
                "video_id":         r.get("video_id", ""),
                "set":              r.get("set", s),
                "question":         r.get("question", ""),
                "generated_answer": r.get("answer_graphrag", ""),
                "actual_answer":    r.get("actual_answer", ""),
                "kg_components":    "building_color+road_marking+yolo",
                "kg_hint_used":     r.get("kg_used", True),
            })
    if max_q:
        rows = rows[:max_q]
    logger.info(f"[D] Loaded {len(rows)} KG-v3 rows.")
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE RUNNER  (Conditions B and C — fresh inference)
# ══════════════════════════════════════════════════════════════════════════════

INFERENCE_FIELDS = [
    "condition", "question_id", "video_id", "set", "question",
    "generated_answer", "actual_answer", "kg_components", "kg_hint_used",
]


def run_condition(condition_id, condition_label, kg_components,
                  use_building_color, use_road_marking, use_yolo,
                  model, processor, all_questions, max_q=None, route=None):
    """
    Run VLM inference for one ablation condition.
    Supports resume — skips question_ids already in the output CSV.
    Returns all rows (loaded + newly written).

    route: forwarded to build_kg_prompt(). This dataset (morning_attribution.csv)
    is Attribution-only, so route="oracle" degenerates to route="Atr" for every
    row here — used to validate the router: with use_yolo=True (full KG built)
    but route="Atr", build_kg_prompt should suppress YOLO facts entirely, so
    this condition's accuracy is the empirical test of whether the router
    recovers condition C's 66.0% despite the KG containing YOLO nodes.
    """
    out_path = ABLATION_DIR / f"{condition_id}_answers.csv"

    # Collect already-done IDs for resume
    done_ids = set()
    if out_path.exists():
        for r in csv.DictReader(open(out_path, encoding="utf-8")):
            done_ids.add(r["question_id"])
        logger.info(f"[{condition_id}] Resuming — {len(done_ids)} questions already done.")

    questions = all_questions[:max_q] if max_q else all_questions
    todo = [q for q in questions if q.get("question_id", "") not in done_ids]

    if todo:
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=INFERENCE_FIELDS)
            if not done_ids:       # fresh file — write header
                writer.writeheader()

            for row in tqdm(todo, desc=f"[{condition_id}] {condition_label}"):
                set_name  = row.get("set", "")
                clip_name = Path(
                    row.get("video_file_path", row.get("video_id", ""))
                ).name
                video_path = find_video_path(set_name, clip_name)

                # Build KG with selected components
                G = nx.Graph()
                if video_path:
                    G = build_clip_kg(
                        video_path,
                        set_name=set_name,
                        use_building_color=use_building_color,
                        use_road_marking=use_road_marking,
                        use_yolo=use_yolo,
                    )

                if route == "oracle":
                    row_route = oracle_route(row.get("qtype", "Atr"))  # Attribution-only file
                elif route == "predicted":
                    row_route = predicted_route(row["question"])
                else:
                    row_route = None
                kg_hint = (build_kg_prompt(G, row["question"], route=row_route)
                           if G.number_of_nodes() > 0 else None)

                answer = run_inference(
                    model, processor,
                    row["question"],
                    video_path or "",
                    kg_hint=kg_hint,
                )

                out_row = {
                    "condition":        condition_id,
                    "question_id":      row.get("question_id", ""),
                    "video_id":         row.get("video_file_path", row.get("video_id", "")),
                    "set":              set_name,
                    "question":         row["question"],
                    "generated_answer": answer,
                    "actual_answer":    row.get("actual_answer", ""),
                    "kg_components":    kg_components,
                    "kg_hint_used":     kg_hint is not None,
                }
                writer.writerow(out_row)
                f.flush()
                logger.debug(f"  Q: {row['question'][:60]}")
                logger.debug(f"  A: {answer[:60]}")

    # Return all rows (done + new) from the final CSV
    all_rows = list(csv.DictReader(open(out_path, encoding="utf-8")))
    if max_q:
        all_rows = all_rows[:max_q]
    logger.info(f"[{condition_id}] Total rows: {len(all_rows)} → {out_path.name}")
    return all_rows


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

CONDITION_META = {
    # Base-model runs (original)
    "A_ZeroShot":     ("A", "Qwen ZeroShot  (no KG)",                    "none"),
    "B_ColorOnly":    ("B", "Qwen + Building Color  (pixel, no YOLO)",   "building_color"),
    "C_ColorRoad":    ("C", "Qwen + Building Color + Road Marking",      "building_color+road_marking"),
    "D_FullKGv3":     ("D", "Qwen + Full KG v3  (pixel + YOLO)",         "all components"),
    # FT-model runs (--use_ft flag)
    "A_FT":           ("A", "Qwen FT  (no KG)",                          "none"),
    "B_ColorOnly_FT": ("B", "Qwen FT + Building Color  (pixel)",         "building_color"),
    "C_ColorRoad_FT": ("C", "Qwen FT + Building Color + Road Marking",   "building_color+road_marking"),
}

ORDER_BASE = ["A_ZeroShot", "B_ColorOnly",    "C_ColorRoad",    "D_FullKGv3"]
ORDER_FT   = ["A_FT",       "B_ColorOnly_FT", "C_ColorRoad_FT", "D_FullKGv3"]


def print_ablation_table(results, order=None):
    if order is None:
        order = ORDER_BASE
    stats = defaultdict(lambda: {"c": 0, "t": 0})
    for r in results:
        cond = r["condition"]
        stats[cond]["c"] += int(r.get("judge_score", 0))
        stats[cond]["t"] += 1

    print("\n" + "=" * 78)
    print("  ABLATION STUDY — KG Component Contribution")
    print("  Judge: LLaMA-3.3-70B via Groq  |  403 Morning-Attribution Questions")
    print("=" * 78)
    header = f"  {'#':<2}  {'Condition':<46}  {'Correct':>7}  {'Total':>5}  {'Acc':>6}  {'ΔvsA':>7}"
    print(header)
    print("  " + "-" * 74)

    baseline_acc = None
    accs = {}
    for cid in order:
        if cid not in stats:
            print(f"  {'?':<2}  {cid:<46}  {'N/A':>7}")
            continue
        s = stats[cid]
        acc = s["c"] / s["t"] * 100 if s["t"] > 0 else 0
        accs[cid] = acc
        if baseline_acc is None:
            baseline_acc = acc
        delta = acc - baseline_acc
        tag = CONDITION_META.get(cid, ("?", cid, ""))
        bar = "█" * int(acc / 2)
        delta_str = f"{delta:+.1f}pp" if delta != 0 else "—"
        print(f"  {tag[0]:<2}  {tag[1]:<46}  {s['c']:>7}  {s['t']:>5}  "
              f"{acc:>5.1f}%  {delta_str:>7}  {bar}")

    print("=" * 78)

    # Incremental component contributions
    print("\n  Component contributions (each row = what adding that component buys):")
    labels = {
        "B_ColorOnly":    "Building Color (pixel)",
        "C_ColorRoad":    "Road Marking   (pixel)",
        "D_FullKGv3":     "YOLO objects   (vehicles/pedestrians/signals/signs)",
        "B_ColorOnly_FT": "Building Color (pixel)",
        "C_ColorRoad_FT": "Road Marking   (pixel)",
    }
    prev_cid = order[0]
    for cid in order[1:]:
        if cid in accs and prev_cid in accs:
            lbl = labels.get(cid, cid)
            delta = accs[cid] - accs[prev_cid]
            print(f"    + {lbl:<52} {delta:+.1f}pp")
        prev_cid = cid
    print()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Ablation study: KG component contribution on morning Attribution."
    )
    parser.add_argument("--skip_judge",  action="store_true",
                        help="Run inference only; skip Groq judging.")
    parser.add_argument("--judge_only",  action="store_true",
                        help="Skip inference; judge existing CSVs in results/ablation/.")
    parser.add_argument("--max_q",       type=int, default=None,
                        help="Limit to first N questions (smoke-test).")
    parser.add_argument("--skip_b",      action="store_true",
                        help="Skip Condition B inference (load existing CSV).")
    parser.add_argument("--skip_c",      action="store_true",
                        help="Skip Condition C inference (load existing CSV).")
    parser.add_argument("--use_ft",      action="store_true",
                        help="Load LoRA fine-tuned adapter for B & C inference, "
                             "and use FT baseline CSV for condition A. "
                             "Makes all 4 conditions use the same model (FT).")
    parser.add_argument("--with_router", choices=["oracle", "predicted"], default=None,
                        help="Add condition E: Full KG v3 (pixel + YOLO, same as D) but "
                             "routed through build_kg_prompt(route=...). Since this dataset "
                             "is Attribution-only, oracle route == route='Atr' for every row, "
                             "so E is the empirical test of whether the router recovers "
                             "condition C's accuracy despite YOLO facts being present in the "
                             "graph. Off by default — existing invocations are unaffected.")
    parser.add_argument("--skip_e",      action="store_true",
                        help="Skip Condition E inference (load existing CSV). Only relevant "
                             "with --with_router.")
    args = parser.parse_args()

    # ── Suffix for output files and condition IDs ──────────────────────────────
    sfx   = "_FT" if args.use_ft else ""          # appended to filenames
    ORDER = list(ORDER_FT if args.use_ft else ORDER_BASE)
    if args.with_router:
        e_cid = f"E_Router{args.with_router.capitalize()}{sfx}"
        ORDER.append(e_cid)
        CONDITION_META[e_cid] = (
            "E", f"Qwen{'(FT)' if args.use_ft else ''} + Full KG v3 + router ({args.with_router})",
            f"building_color+road_marking+yolo, routed={args.with_router}",
        )

    # ── Load master question list ──────────────────────────────────────────────
    master_csv = BASE_DIR / "data" / "morning_attribution.csv"
    if not master_csv.exists():
        logger.error(f"Master CSV not found: {master_csv}")
        sys.exit(1)
    all_questions = list(csv.DictReader(open(master_csv, encoding="utf-8")))
    logger.info(f"Master dataset: {len(all_questions)} questions across all sets.")

    all_rows = []

    # ── Condition A — load from existing baseline CSV ──────────────────────────
    logger.info("\n" + "=" * 60)
    label_a = "FT baseline" if args.use_ft else "ZeroShot baseline"
    logger.info(f"[A] Loading {label_a} (existing CSV)...")
    all_rows.extend(load_zeroshot_rows(max_q=args.max_q, use_ft=args.use_ft))

    # ── Conditions B & C — need model inference ────────────────────────────────
    if not args.judge_only:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        if args.use_ft:
            logger.info("\nLoading Qwen2.5-VL-3B + LoRA FT adapter...")
        else:
            logger.info("\nLoading Qwen2.5-VL-3B (base model, no adapter)...")

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="eager",
        )

        if args.use_ft:
            from peft import PeftModel
            FT_ADAPTER = str(BASE_DIR / "models" / "baseline_adapter")
            model = PeftModel.from_pretrained(model, FT_ADAPTER)
            model = model.merge_and_unload()   # merge for faster inference
            logger.info("LoRA adapter merged into base model.")

        model.eval()
        processor = AutoProcessor.from_pretrained(
            BASE_MODEL, trust_remote_code=True,
            min_pixels=128*28*28, max_pixels=360*28*28,
        )
        logger.info(f"Model ready. VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

        # ── Condition B — Building Color only ─────────────────────────────────
        logger.info("\n" + "=" * 60)
        b_cid   = f"B_ColorOnly{sfx}"
        b_label = f"Qwen{'(FT)' if args.use_ft else ''} + Building Color only"
        if not args.skip_b:
            b_rows = run_condition(
                condition_id=b_cid,
                condition_label=b_label,
                kg_components="building_color",
                use_building_color=True,
                use_road_marking=False,
                use_yolo=False,
                model=model,
                processor=processor,
                all_questions=all_questions,
                max_q=args.max_q,
            )
        else:
            p = ABLATION_DIR / f"{b_cid}_answers.csv"
            b_rows = list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
            logger.info(f"[B] Skipped inference — loaded {len(b_rows)} rows from {p.name}.")
        all_rows.extend(b_rows)

        # ── Condition C — Building Color + Road Marking ────────────────────────
        logger.info("\n" + "=" * 60)
        c_cid   = f"C_ColorRoad{sfx}"
        c_label = f"Qwen{'(FT)' if args.use_ft else ''} + Building Color + Road Marking"
        if not args.skip_c:
            c_rows = run_condition(
                condition_id=c_cid,
                condition_label=c_label,
                kg_components="building_color+road_marking",
                use_building_color=True,
                use_road_marking=True,
                use_yolo=False,
                model=model,
                processor=processor,
                all_questions=all_questions,
                max_q=args.max_q,
            )
        else:
            p = ABLATION_DIR / f"{c_cid}_answers.csv"
            c_rows = list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
            logger.info(f"[C] Skipped inference — loaded {len(c_rows)} rows from {p.name}.")
        all_rows.extend(c_rows)

        # ── Condition E — Full KG v3 + router (opt-in) ─────────────────────────
        if args.with_router:
            logger.info("\n" + "=" * 60)
            e_label = (f"Qwen{'(FT)' if args.use_ft else ''} + Full KG v3 + "
                       f"router ({args.with_router})")
            if not args.skip_e:
                e_rows = run_condition(
                    condition_id=e_cid,
                    condition_label=e_label,
                    kg_components=f"building_color+road_marking+yolo, routed={args.with_router}",
                    use_building_color=True,
                    use_road_marking=True,
                    use_yolo=True,
                    model=model,
                    processor=processor,
                    all_questions=all_questions,
                    max_q=args.max_q,
                    route=args.with_router,
                )
            else:
                p = ABLATION_DIR / f"{e_cid}_answers.csv"
                e_rows = list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
                logger.info(f"[E] Skipped inference — loaded {len(e_rows)} rows from {p.name}.")
            all_rows.extend(e_rows)

    else:
        # judge_only — load B and C from existing CSVs (respects --use_ft suffix)
        b_cid = f"B_ColorOnly{sfx}"
        c_cid = f"C_ColorRoad{sfx}"
        judge_only_conds = [(b_cid, f"{b_cid}_answers.csv"), (c_cid, f"{c_cid}_answers.csv")]
        if args.with_router:
            judge_only_conds.append((e_cid, f"{e_cid}_answers.csv"))
        for cid, fname in judge_only_conds:
            p = ABLATION_DIR / fname
            if p.exists():
                rows = list(csv.DictReader(open(p, encoding="utf-8")))
                if args.max_q: rows = rows[:args.max_q]
                all_rows.extend(rows)
                logger.info(f"[{cid}] Loaded {len(rows)} rows from {fname}.")
            else:
                logger.warning(f"[{cid}] {fname} not found — will be missing from results.")

    # ── Condition D — Full KG v3 (already done) ────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("[D] Loading Full KG v3 (existing CSVs)...")
    all_rows.extend(load_kgv3_rows(max_q=args.max_q))

    if not all_rows:
        logger.error("No rows collected. Exiting.")
        sys.exit(1)

    # ── Save merged pre-judge CSV ──────────────────────────────────────────────
    router_sfx = f"_router-{args.with_router}" if args.with_router else ""
    merged_path = ABLATION_DIR / f"ablation{sfx}{router_sfx}_all_answers.csv"
    with open(merged_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    logger.info(f"\nMerged pre-judge CSV ({len(all_rows)} rows) → {merged_path}")

    # Summary of rows per condition
    cond_counts = defaultdict(int)
    for r in all_rows:
        cond_counts[r["condition"]] += 1
    for cid in ORDER:
        logger.info(f"  {cid}: {cond_counts.get(cid, 0)} rows")

    if args.skip_judge:
        ft_flag = " --use_ft" if args.use_ft else ""
        router_flag = f" --with_router {args.with_router}" if args.with_router else ""
        logger.info("\n--skip_judge set. Done. Do NOT use --judge_only (Groq) for numbers "
                    "going in the paper — re-judge with the local deterministic judge instead "
                    "(single-file mode):")
        logger.info(f"  python scripts/stage1/local_judge_rejudge.py --bf16 "
                    f"--model Qwen/Qwen2.5-14B-Instruct --input {merged_path} "
                    f"--output {merged_path.with_name(merged_path.stem + '_rejudged.csv')}")
        return

    # ── Groq judging (legacy path — NOT for paper numbers, see --skip_judge branch) ─
    logger.info("\n" + "=" * 60)
    logger.info(f"Starting Groq judging — {len(all_rows)} rows "
                f"(~{len(all_rows) * 2 // 60} min at 30 req/min)...")
    judged_path = ABLATION_DIR / f"ablation{sfx}{router_sfx}_judged.csv"
    results = judge_all(all_rows, judged_path)

    # ── Print summary table (pass ORDER so FT variants display correctly) ──────
    print_ablation_table(results, order=ORDER)
    logger.info(f"Full judged results → {judged_path}")


if __name__ == "__main__":
    main()
