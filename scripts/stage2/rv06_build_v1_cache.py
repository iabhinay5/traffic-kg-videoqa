"""
rv06 — build the OLD paper's per-clip KG (graphrag_eval_v3: pixel features + YOLOv8n) for clips
outside the old test set, so the v1_flat / v1_router baselines get the same context on the
held-out cameras as on test. Writes into results/kg_cache_v3/ exactly as the old pipeline did;
clips already cached (the 248 test clips) are never rebuilt or touched.

Run from $CAPSTONE_BASE so ultralytics finds the yolov8n.pt the old runs used.

  cd $CAPSTONE_BASE && python code_rev/scripts/stage2/rv06_build_v1_cache.py \
      --questions results/revision/questions_eval_afternoon.jsonl
"""

import argparse
from pathlib import Path

import rv_common as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--questions", required=True)
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    qpath = Path(args.questions)
    if not qpath.is_absolute() and not qpath.exists():
        qpath = B / qpath
    if qpath.name == "overall_judged.csv":
        raise SystemExit("test clips are already cached; this script is for the other splits")

    import graphrag_eval_v3 as V3     # reads CAPSTONE_BASE at import
    clips = sorted({(r["set"], Path(r["video_file_path"]).name) for r in R.load_questions(qpath)})
    built = cached = missing = 0
    for s, clip in clips:
        key = f"{s}/{clip}"
        if V3.load_kg(key) is not None:
            cached += 1
            continue
        vp = R.find_video_path(B, s, clip)
        if not vp:
            missing += 1
            continue
        V3.save_kg(V3.build_clip_kg_v3(vp, set_name=s), key)
        built += 1
        if built % 20 == 0:
            print(f"  built {built}", flush=True)
    print(f"{qpath.name}: {len(clips)} clips — built {built}, already cached {cached}, video missing {missing}")


if __name__ == "__main__":
    main()
