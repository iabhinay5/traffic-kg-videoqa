"""
rv30 — detector-based perception for STSG v3 (PLAN.md Phase 2 item 0). DEV CLIPS FIRST; nothing here is
part of the frozen v2.

For every clip of a question list: YOLO11x + BoT-SORT (2 s buffer) tracks, filtered exactly as in rv27
(person conf, sky, fixture, duplicate, short), sampled at 5 fps into the motion tracker's record layout
(rv28.det_record). Non-track fields (frame size, duration, the background-image static facts in "pixel")
are copied from the clip's motion perception record, because they do not depend on the tracker.
Writes results/revision/stsg/perception_det/<key>.json; existing records are skipped (resumable).

Then, CPU only:
  python scripts/stage2/rv02_build_stsg.py --split dev --tag _det --graphs_only    # calibration + graphs_det/
  python scripts/stage2/rv03_graph_check.py --questions results/revision/questions_dev.jsonl --tag _det

  python scripts/stage2/rv30_detector_perception.py --split dev [--shard 0/2]
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2

import rv_common as R
from rv27_detector_compare import TRACKER_YAML, fixtures, track_clip, decide
from rv28_kg_demo import det_record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--split", choices=list(R.SPLITS), default="dev")
    ap.add_argument("--questions", help="question list instead of --split")
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit_clips", type=int)
    args = ap.parse_args()
    from ultralytics import YOLO

    B = R.base_dir(args.base_dir)
    sdir = B / "results" / "revision" / "stsg"
    if args.questions:
        qpath = Path(args.questions)
    elif args.split == "test_morning":
        qpath = R.default_test_csv(B)
    else:
        qpath = B / "results" / "revision" / f"questions_{args.split}.jsonl"
    if not qpath.exists():
        raise SystemExit(f"{qpath} missing (rv02_build_stsg.py --split {args.split} writes it)")
    rows = R.load_questions(qpath)
    clips = list(dict.fromkeys((r["set"], r["video_file_path"]) for r in rows))
    k, n = map(int, args.shard.split("/"))
    clips = clips[k::n][:args.limit_clips]
    pdir = R.out_dir(B, "stsg", "perception_det")
    tyaml = pdir / "botsort_2s.yaml"
    tyaml.write_text(TRACKER_YAML)
    print(f"{len(clips)} clips (shard {args.shard}) from {qpath.name}", flush=True)

    t_all, done, skipped, failed = [], 0, 0, 0
    totals = Counter()
    fix_cache = {}
    for i, (set_name, vfp) in enumerate(clips):
        key = R.clip_key(set_name, vfp)
        out = pdir / f"{key}.json"
        if out.exists():
            skipped += 1
            continue
        mp = sdir / "perception" / f"{key}.json"
        src = R.find_video_path(B, set_name, vfp)
        if not mp.exists() or not src:
            failed += 1
            print(f"  [{i}] {key}: {'no motion record' if not mp.exists() else 'no video'}, skipped", flush=True)
            continue
        try:
            t0 = time.time()
            model = YOLO(args.model)                        # fresh tracker state per clip
            cal = R.load_calibration(B, set_name) or {}
            geo = cal.get("geometry")
            if set_name not in fix_cache:
                fix_cache[set_name] = fixtures(model, sdir / "camera" / f"{set_name}_bg.jpg", args.conf,
                                               args.imgsz, args.device)
            per_frame = track_clip(model, src, tyaml, args.conf, args.imgsz, args.device)
            verdict, cls = decide(per_frame, fix_cache[set_name], geo)
            cap = cv2.VideoCapture(str(src))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            cap.release()
            rec = det_record(json.load(open(mp)), per_frame, verdict, cls, fps)
            rec["det_filter"] = dict(Counter(v for v in verdict.values()))
            rec["det_model"] = args.model
            json.dump(rec, open(out, "w"))
            totals.update(t["cls"] for t in rec["tracks"].values())
            t_all.append(time.time() - t0)
            done += 1
        except Exception as e:
            failed += 1
            print(f"  [{i}] {key} FAILED: {e}", flush=True)
        if done and done % 10 == 0:
            print(f"  [{i + 1}/{len(clips)}] {sum(t_all) / len(t_all):.1f}s/clip, tracks so far {dict(totals)}", flush=True)
    print(f"done {done}, already there {skipped}, failed {failed}; tracks {dict(totals)} -> {pdir}")


if __name__ == "__main__":
    main()
