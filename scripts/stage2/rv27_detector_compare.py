"""
rv27 — perception diagnostic: motion tracker (current STSG perception) vs a detector + tracker
(ultralytics model.track) on the same clips. Not part of the frozen method; filter values are fixed
up front and judged on dev clips, not tuned on audit clips.

Detector post-filters (2026-11-09):
  fixture   a person / train track whose median box overlaps (IoU >= FIXTURE_IOU) a person / train
            detection in the camera's multi-clip background image is a permanent fixture (sign,
            construction board, lamp): people who walk or wait are absent from that median image.
  sky       a track whose median bottom edge is above the far end of the road (road_far_y - SKY_MARGIN)
            is not on the ground (e.g. a street lamp read as a train).
  conf      person tracks need median confidence >= PERSON_CONF (boards are weak person detections);
            others >= OTHER_CONF.
  short     tracks seen in fewer than MIN_FRAMES frames are not counted (flicker).
Tracker: BoT-SORT with a 2 s buffer (fewer ID switches than ByteTrack's 1 s default).

Output per clip:
  fact_audit/compare/{key}_cmp.mp4   top: motion tracks; bottom: detector tracks (removed ones grey, dashed)
  fact_audit/compare/summary.csv     distinct tracks per class for both methods + removed per reason

  python scripts/stage2/rv27_detector_compare.py --model yolo11x.pt --only Set_02__clip_001 ...
  python scripts/stage2/rv27_detector_compare.py --model yolo11x.pt --dev_n 2       # 2 clips from each dev camera
"""

import argparse
import csv
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import rv_common as R
from rv42_fact_audit import _boundaries, _LINES, _BOX_COLS, boxes as motion_boxes

KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 6: "train", 7: "truck"}
GROUP = {"person": "person/cyclist", "bicycle": "person/cyclist", "car": "vehicle", "motorcycle": "vehicle",
         "bus": "large vehicle", "train": "large vehicle", "truck": "large vehicle"}
MOTION_GROUP = {"vehicle": "vehicle", "large_vehicle": "large vehicle", "person_or_cyclist": "person/cyclist"}
FIXTURE_CLASSES = {"person", "train"}
FIXTURE_IOU = 0.5
SKY_MARGIN = 0.08
PERSON_CONF = 0.5
OTHER_CONF = 0.35
MIN_FRAMES = 10
DUP_IOU = 0.5
DUP_SHARE = 0.7
TRACKER_YAML = """tracker_type: botsort
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.25
track_buffer: 60
match_thresh: 0.8
fuse_score: True
gmc_method: none
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: False
model: auto
"""


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def draw_common(fr, geo, t):
    h, w = fr.shape[:2]
    th = max(2, w // 480)
    for kind, o, pos, start in _boundaries(geo):
        col = _LINES[kind][1]
        if o == "h":
            cv2.line(fr, (0, int(pos * h)), (w, int(pos * h)), col, th)
        else:
            cv2.line(fr, (int(pos * w), int(start * h)), (int(pos * w), h), col, th)
    clock = f"{t:4.1f} s"
    sc = 2.0 * w / 1920
    (tw, tht), _ = cv2.getTextSize(clock, cv2.FONT_HERSHEY_SIMPLEX, sc, 4)
    cv2.rectangle(fr, (10, 10), (30 + tw, 30 + tht), (0, 0, 0), -1)
    cv2.putText(fr, clock, (20, 20 + tht), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 4, cv2.LINE_AA)


def banner(fr, text):
    h, w = fr.shape[:2]
    sc = 1.0 * w / 1280
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
    cv2.rectangle(fr, (w - tw - 30, 10), (w - 10, 30 + tht), (0, 0, 0), -1)
    cv2.putText(fr, text, (w - tw - 20, 20 + tht), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 2, cv2.LINE_AA)


def label_box(fr, box, txt, col, dashed=False):
    x1, y1, x2, y2 = [int(v) for v in box]
    th = max(2, fr.shape[1] // 480) + (0 if dashed else 1)
    if dashed:
        for (a, b) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
            n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // 12))
            for i in range(0, n, 2):
                p = (int(a[0] + (b[0] - a[0]) * i / n), int(a[1] + (b[1] - a[1]) * i / n))
                q = (int(a[0] + (b[0] - a[0]) * (i + 1) / n), int(a[1] + (b[1] - a[1]) * (i + 1) / n))
                cv2.line(fr, p, q, col, th)
    else:
        cv2.rectangle(fr, (x1, y1), (x2, y2), col, th)
    sc = (0.8 if dashed else 1.1) * fr.shape[1] / 1920
    (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
    cv2.rectangle(fr, (x1, max(0, y1 - tht - 12)), (x1 + tw + 10, max(tht + 12, y1)), col, -1)
    cv2.putText(fr, txt, (x1 + 5, max(tht + 6, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 2, cv2.LINE_AA)


def fixtures(model, bg_path, conf, imgsz, device):
    """person / train boxes the detector finds in the camera's multi-clip background image (normalised)."""
    img = cv2.imread(str(bg_path)) if bg_path and Path(bg_path).exists() else None
    if img is None:
        return []
    h, w = img.shape[:2]
    r = model.predict(img, classes=[c for c, n in KEEP.items() if n in FIXTURE_CLASSES], conf=conf,
                      imgsz=imgsz, device=device, verbose=False)[0]
    return [(KEEP[int(c)], [x1 / w, y1 / h, x2 / w, y2 / h])
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())]


def track_clip(model, src, tracker_yaml, conf, imgsz, device):
    """Pass 1: per-frame detections {frame: [(tid, cls, box_norm, conf)]}."""
    per_frame = defaultdict(list)
    for i, r in enumerate(model.track(source=str(src), stream=True, persist=True, tracker=str(tracker_yaml),
                                      classes=list(KEEP), conf=conf, imgsz=imgsz, device=device, verbose=False)):
        b = r.boxes
        if b is None or b.id is None:
            continue
        h, w = r.orig_shape
        for (x1, y1, x2, y2), tid, c, s in zip(b.xyxy.cpu().numpy(), b.id.cpu().numpy().astype(int),
                                              b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()):
            per_frame[i].append((int(tid), KEEP.get(int(c), "?"), [x1 / w, y1 / h, x2 / w, y2 / h], float(s)))
    return per_frame


def decide(per_frame, fix, geo):
    """Pass 2: one verdict per track: 'keep' or the removal reason."""
    tr = defaultdict(lambda: {"cls": Counter(), "boxes": [], "conf": []})
    for dets in per_frame.values():
        for tid, c, box, s in dets:
            tr[tid]["cls"][c] += 1
            tr[tid]["boxes"].append(box)
            tr[tid]["conf"].append(s)
    far = (geo or {}).get("road_far_y", 0.0)
    verdict, cls = {}, {}
    for tid, d in tr.items():
        c = d["cls"].most_common(1)[0][0]
        cls[tid] = c
        mb = np.median(np.array(d["boxes"]), axis=0)
        if len(d["boxes"]) < MIN_FRAMES:
            verdict[tid] = "short"
        elif mb[3] < far - SKY_MARGIN:
            verdict[tid] = "sky"
        elif c in FIXTURE_CLASSES and any(iou(mb, fb) >= FIXTURE_IOU for _, fb in fix):
            verdict[tid] = "fixture"
        elif np.median(d["conf"]) < (PERSON_CONF if c == "person" else OTHER_CONF):
            verdict[tid] = "low conf"
        else:
            verdict[tid] = "keep"
    # duplicate: two kept tracks on the same object (IoU >= DUP_IOU in >= DUP_SHARE of their shared
    # frames, e.g. one car tracked as both 'car' and 'truck') -> drop the shorter one
    at = defaultdict(dict)
    for i, dets in per_frame.items():
        for tid, _, box, _ in dets:
            at[tid][i] = box
    kept = sorted((t for t, v in verdict.items() if v == "keep"), key=lambda t: -len(at[t]))
    for a_i, a in enumerate(kept):
        if verdict[a] != "keep":
            continue
        for b in kept[a_i + 1:]:
            if verdict[b] != "keep":
                continue
            shared = set(at[a]) & set(at[b])
            if len(shared) >= 5 and np.mean([iou(at[a][f], at[b][f]) >= DUP_IOU for f in shared]) >= DUP_SHARE:
                verdict[b] = "duplicate"
    return verdict, cls


def render(src, per_frame, verdict, cls, geo, fps, h_out):
    cap = cv2.VideoCapture(str(src))
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        draw_common(fr, geo, i / fps)
        for tid, c, b, _ in per_frame.get(i, []):
            box = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
            v = verdict.get(tid, "short")
            if v == "keep":
                label_box(fr, box, f"T{tid} {cls[tid][:3]}", _BOX_COLS[tid % len(_BOX_COLS)])
            elif v != "short":
                label_box(fr, box, f"removed: {v}", (150, 150, 150), dashed=True)
        yield cv2.resize(fr, (1280, h_out))
        i += 1
    cap.release()


def compare_clip(B, k, model_name, conf, imgsz, device, tyaml, cdir):
    """Detector + filters on one clip; writes compare/{k}_cmp.mp4 (motion on top, detector below).
    Needs fact_audit/media_all/{k}_all.mp4 (rv42 boxes --all_tracks)."""
    from ultralytics import YOLO, RTDETR
    od = B / "results" / "revision" / "fact_audit"
    sdir = B / "results" / "revision" / "stsg"
    model = (RTDETR if "rtdetr" in model_name else YOLO)(model_name)   # fresh tracker state per clip
    cam, clip = k.split("__", 1)
    src = R.find_video_path(B, cam, clip + ".mp4")
    cal = R.load_calibration(B, cam) or {}
    geo = cal.get("geometry")
    fix = fixtures(model, sdir / "camera" / f"{cam}_bg.jpg", conf, imgsz, device)
    per_frame = track_clip(model, src, tyaml, conf, imgsz, device)
    verdict, cls = decide(per_frame, fix, geo)
    cap = cv2.VideoCapture(str(src))
    fps, W, H = cap.get(cv2.CAP_PROP_FPS) or 25.0, cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    h_out = int(1280 * H / W)
    mot = cv2.VideoCapture(str(od / "media_all" / f"{k}_all.mp4"))
    tmp = cdir / f"{k}_cmp.tmp.mp4"
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 2 * h_out))
    for fr in render(src, per_frame, verdict, cls, geo, fps, h_out):
        ok, m = mot.read()
        m = cv2.resize(m, (1280, h_out)) if ok else np.zeros_like(fr)
        banner(m, "CURRENT: pixel-motion tracker")
        banner(fr, f"DETECTOR: {Path(model_name).stem} + BoT-SORT, filtered")
        out.write(np.vstack([m, fr]))
    out.release()
    mot.release()
    dst = cdir / f"{k}_cmp.mp4"
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", "-crf", "24", str(dst)], check=False)
        tmp.unlink(missing_ok=True)
    else:
        tmp.replace(dst)
    return per_frame, verdict, cls, fps, fix, cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--dev_n", type=int, default=0, help="also run the first N clips of each dev camera")
    ap.add_argument("--conf", type=float, default=0.25, help="detector threshold before the track filters")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    od = B / "results" / "revision" / "fact_audit"
    cdir = od / "compare"
    cdir.mkdir(exist_ok=True)
    sdir = B / "results" / "revision" / "stsg"
    keys = list(args.only)
    for cam in (R.SPLITS["dev"] if args.dev_n else []):
        keys += sorted(p.stem for p in (sdir / "graphs").glob(f"{cam}__*.json"))[:args.dev_n]
    missing = [k for k in keys if not (od / "media_all" / f"{k}_all.mp4").exists()]
    if missing:
        motion_boxes(B, missing, all_tracks=True)
    tyaml = cdir / "botsort_2s.yaml"
    tyaml.write_text(TRACKER_YAML)
    rows = []
    for k in keys:
        per_frame, verdict, cls, fps, fix, cal = compare_clip(B, k, args.model, args.conf, args.imgsz, args.device,
                                                              tyaml, cdir)
        per = json.load(open(sdir / "perception" / f"{k}.json"))
        mstats = Counter(MOTION_GROUP.get(t.get("cls"), t.get("cls")) for t in per["tracks"].values()
                         if len(t["obs"]) >= 3)
        mstats["stationary (motion only)"] = len((cal.get("stationary") or {}).get(k, []))
        dstats = Counter(GROUP[cls[t]] for t, v in verdict.items() if v == "keep")
        removed = Counter(v for v in verdict.values() if v not in ("keep", "short"))
        split = "dev" if k.split("__")[0] in R.SPLITS["dev"] else "audit"
        for g in ["vehicle", "large vehicle", "person/cyclist", "stationary (motion only)"]:
            rows.append({"clip": k, "split": split, "class": g, "motion_tracks": mstats.get(g, 0),
                         "detector_tracks": dstats.get(g, 0)})
        rows.append({"clip": k, "split": split, "class": "removed: " + ", ".join(f"{a} {b}" for a, b in removed.items()),
                     "motion_tracks": "", "detector_tracks": sum(removed.values())})
        print(f"{k} [{split}]: motion {dict(mstats)} | detector kept {dict(dstats)} | removed {dict(removed)} "
              f"| fixtures in background: {[c for c, _ in fix]}", flush=True)
    with open(cdir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "split", "class", "motion_tracks", "detector_tracks"])
        w.writeheader()
        w.writerows(rows)
    print("->", cdir)


if __name__ == "__main__":
    main()
