"""
rv38 -- SKY OBJECTS (airplanes) per clip, for the KG builder (KT_HANDOFF fix 5, 2026-11-18).

Why separate from rv30: rv30 keeps only road classes and its 'sky' filter (rv27.decide) removes every track above
the road, so planes never reach the tracks. Re-running rv30 would also change the frozen car tracks. This script
only adds a new file per clip and touches nothing else.

YOLO11x (COCO class 4 'airplane') + BoT-SORT, low thresholds (planes are small, Set_28 is on an airport approach),
every 2nd frame. Per track: first / last time, frames, mean confidence, image side at start / end, and a crop of the
most confident detection (crops/<key>_<tid>.jpg) so a human can check what was detected.
Writes results/revision/stsg/sky_objects/<key>.json (resumable: existing files are skipped).

  python scripts/stage2/rv38_sky_objects.py --clips Set_28__clip_000,Set_11__clip_033
  python scripts/stage2/rv38_sky_objects.py --clips @/path/clips.txt          # one key per line (or a JSON list)
  python scripts/stage2/rv38_sky_objects.py --split dev --sets Set_28
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import rv_common as R

AIRPLANE = 4
MIN_FRAMES = 3                  # sampled frames (every 2nd frame -> ~0.25 s at 25 fps)
TRACKER_YAML = """tracker_type: botsort
track_high_thresh: 0.15
track_low_thresh: 0.05
new_track_thresh: 0.15
track_buffer: 60
match_thresh: 0.8
fuse_score: True
gmc_method: none
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: False
model: auto
"""


def side(cx):
    return "left" if cx < 1 / 3 else ("centre" if cx < 2 / 3 else "right")


def clip_list(args, B):
    if args.clips:
        s = args.clips
        if s.startswith("@"):
            txt = Path(s[1:]).read_text(encoding="utf-8").strip()
            keys = json.loads(txt) if txt.startswith("[") else [l.strip() for l in txt.splitlines() if l.strip()]
        else:
            keys = [k.strip() for k in s.split(",") if k.strip()]
        return [(k.split("__")[0], k.split("__")[1] + ".mp4") for k in keys]
    rows = R.load_questions(B / "results" / "revision" / f"questions_{args.split}.jsonl")
    sets = set(args.sets.split(",")) if args.sets else None
    return list(dict.fromkeys((r["set"], r["video_file_path"]) for r in rows if not sets or r["set"] in sets))


def run_clip(model, src, tyaml, a, cdir, key):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    tr = defaultdict(lambda: {"t": [], "box": [], "conf": [], "best": (0.0, None)})
    for i, r in enumerate(model.track(source=str(src), stream=True, persist=True, tracker=str(tyaml),
                                      classes=[AIRPLANE], conf=a.conf, imgsz=a.imgsz, device=a.device,
                                      vid_stride=2, verbose=False)):
        b = r.boxes
        if b is None or b.id is None:
            continue
        h, w = r.orig_shape
        for (x1, y1, x2, y2), tid, s in zip(b.xyxy.cpu().numpy(), b.id.cpu().numpy().astype(int),
                                            b.conf.cpu().numpy()):
            d = tr[int(tid)]
            d["t"].append(round(i * 2 / fps, 2))
            d["box"].append([x1 / w, y1 / h, x2 / w, y2 / h])
            d["conf"].append(float(s))
            if s > d["best"][0]:
                pad = 30
                crop = r.orig_img[max(0, int(y1) - pad):int(y2) + pad, max(0, int(x1) - pad):int(x2) + pad]
                d["best"] = (float(s), crop.copy())
    out = []
    for tid, d in sorted(tr.items()):
        if len(d["t"]) < MIN_FRAMES:
            continue
        bx = np.array(d["box"])
        cx = (bx[:, 0] + bx[:, 2]) / 2
        cy = (bx[:, 1] + bx[:, 3]) / 2
        if d["best"][1] is not None and d["best"][1].size:
            cv2.imwrite(str(cdir / f"{key}_{tid}.jpg"), cv2.resize(d["best"][1], None, fx=3, fy=3,
                                                                  interpolation=cv2.INTER_NEAREST))
        out.append({"id": tid, "cls": "airplane", "first": d["t"][0], "last": d["t"][-1], "frames": len(d["t"]),
                    "mean_conf": round(float(np.mean(d["conf"])), 3), "max_conf": round(float(np.max(d["conf"])), 3),
                    "side_start": side(cx[0]), "side_end": side(cx[-1]),
                    "dx": round(float(cx[-1] - cx[0]), 3), "dy": round(float(cy[-1] - cy[0]), 3),
                    "median_box": [round(float(v), 4) for v in np.median(bx, 0)]})
    return {"duration": round(n / fps, 2), "fps": fps, "objects": out}


SKY_TOP = 0.65          # tiles cover the upper 65 % of the frame (Set_28 planes: y 0.43-0.48)
N_TILES = 4             # overlapping tiles across the width
LINK_GAP_S = 2.0        # tiles mode: detections up to 2 s apart and close in the image join one track
MIN_HITS = 4            # tiles mode: a track needs >= 4 sampled frames (~0.5 s at stride 4)


def run_clip_tiles(model, src, a, cdir, key, stride=4):
    """2026-11-23 (recall test): the full-frame pass found 3 of ~6 planes in Set_28 (small, at dusk). Here every
    `stride`-th frame, the sky part is cut into N_TILES overlapping tiles, each run at imgsz (zoom ~2x),
    detections mapped back to the frame, duplicates across tiles merged, then linked over time."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tracks = []                                     # each: {"t": [], "c": [], "box": [], "conf": [], "best": (s, crop)}
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % stride:
            i += 1
            continue
        H, W = fr.shape[:2]
        sky_h = int(SKY_TOP * H)
        tw = int(W / (N_TILES - (N_TILES - 1) * 0.25))
        xs = [int(k * tw * 0.75) for k in range(N_TILES)]
        dets = []
        for x0 in xs:
            tile = fr[:sky_h, x0:min(W, x0 + tw)]
            r = model.predict(tile, classes=[AIRPLANE], conf=a.conf, imgsz=a.imgsz, device=a.device, verbose=False)[0]
            for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                dets.append([(x1 + x0) / W, y1 / H, (x2 + x0) / W, y2 / H, float(s)])
        merged = []                                 # same plane seen in two overlapping tiles
        for d in sorted(dets, key=lambda d: -d[4]):
            c = ((d[0] + d[2]) / 2, (d[1] + d[3]) / 2)
            if all(np.hypot(c[0] - (m[0] + m[2]) / 2, c[1] - (m[1] + m[3]) / 2) > 0.02 for m in merged):
                merged.append(d)
        t = round(i / fps, 2)
        for d in merged:
            c = ((d[0] + d[2]) / 2, (d[1] + d[3]) / 2)
            best, bd = None, None
            for tr in tracks:
                dt = t - tr["t"][-1]
                dist = np.hypot(c[0] - tr["c"][-1][0], c[1] - tr["c"][-1][1])
                if 0 < dt <= LINK_GAP_S and dist <= 0.04 + 0.03 * dt and (bd is None or dist < bd):
                    best, bd = tr, dist
            if best is None:
                best = {"t": [], "c": [], "box": [], "conf": [], "best": (0.0, None)}
                tracks.append(best)
            best["t"].append(t)
            best["c"].append(c)
            best["box"].append(d[:4])
            best["conf"].append(d[4])
            if d[4] > best["best"][0]:
                x1, y1, x2, y2 = int(d[0] * W), int(d[1] * H), int(d[2] * W), int(d[3] * H)
                best["best"] = (d[4], fr[max(0, y1 - 30):y2 + 30, max(0, x1 - 30):x2 + 30].copy())
        i += 1
    cap.release()
    out = []
    for tid, tr in enumerate(tracks, 1):
        if len(tr["t"]) < MIN_HITS:
            continue
        bx = np.array(tr["box"])
        cx = (bx[:, 0] + bx[:, 2]) / 2
        cy = (bx[:, 1] + bx[:, 3]) / 2
        if tr["best"][1] is not None and tr["best"][1].size:
            cv2.imwrite(str(cdir / f"{key}_{tid}.jpg"), cv2.resize(tr["best"][1], None, fx=3, fy=3,
                                                                  interpolation=cv2.INTER_NEAREST))
        out.append({"id": tid, "cls": "airplane", "first": tr["t"][0], "last": tr["t"][-1], "frames": len(tr["t"]),
                    "mean_conf": round(float(np.mean(tr["conf"])), 3), "max_conf": round(float(np.max(tr["conf"])), 3),
                    "side_start": side(cx[0]), "side_end": side(cx[-1]),
                    "dx": round(float(cx[-1] - cx[0]), 3), "dy": round(float(cy[-1] - cy[0]), 3),
                    "median_box": [round(float(v), 4) for v in np.median(bx, 0)]})
    return {"duration": round(n / fps, 2), "fps": fps, "objects": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--clips", help="comma list of clip keys, or @file")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--sets", help="comma list of sets (with --split)")
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tiles", action="store_true", help="sky tiles at zoom (recall test) -> sky_objects_tiles/")
    args = ap.parse_args()
    from ultralytics import YOLO

    B = R.base_dir(args.base_dir)
    if args.tiles and args.imgsz == 1920:
        args.imgsz = 1280                       # a tile is ~640 px wide: 1280 = 2x zoom
    odir = R.out_dir(B, "stsg", "sky_objects_tiles" if args.tiles else "sky_objects")
    cdir = odir / "crops"
    cdir.mkdir(exist_ok=True)
    tyaml = odir / "botsort_sky.yaml"
    tyaml.write_text(TRACKER_YAML)
    clips = clip_list(args, B)
    print(f"{len(clips)} clips -> {odir}", flush=True)
    done = skipped = failed = 0
    for i, (set_name, vfp) in enumerate(clips):
        key = R.clip_key(set_name, vfp)
        out = odir / f"{key}.json"
        if out.exists():
            skipped += 1
            continue
        src = R.find_video_path(B, set_name, vfp)
        if not src:
            failed += 1
            print(f"  [{i}] {key}: no video, skipped", flush=True)
            continue
        t0 = time.time()
        try:
            res = (run_clip_tiles(YOLO(args.model), src, args, cdir, key) if args.tiles else
                   run_clip(YOLO(args.model), src, tyaml, args, cdir, key))   # fresh tracker per clip
        except Exception as e:
            failed += 1
            print(f"  [{i}] {key} FAILED: {e}", flush=True)
            continue
        res.update(clip=key, model=args.model, conf=args.conf, imgsz=args.imgsz,
                   method="sky tiles" if args.tiles else "full frame + tracker")
        json.dump(res, open(out, "w"), indent=1)
        done += 1
        print(f"  [{i + 1}/{len(clips)}] {key}: {len(res['objects'])} airplane track(s) "
              + "; ".join(f"#{o['id']} {o['first']:g}-{o['last']:g}s {o['side_start']}->{o['side_end']} "
                          f"conf {o['mean_conf']}" for o in res["objects"]) + f"  ({time.time() - t0:.0f}s)", flush=True)
    print(f"done {done}, already there {skipped}, failed {failed}")


if __name__ == "__main__":
    main()
