"""
rv34 -- AUTOMATIC traffic-light positions per camera (replaces hand-placed marks; representation lab, 2026-11-16).

For each camera: sample frames from several clips, detect COCO class 9 'traffic light' with YOLO at high resolution
(far heads are ~10 px), align every frame to the camera's reference frame (phase correlation: shake / re-framing),
cluster the detections and keep the heads found in at least MIN_SUPPORT of the frames (a real signal is always
there; false detections come and go). Lit / unlit does not matter here: positions only. The state is read later,
per frame, inside these boxes (replab/scene_state.py).

Writes results/revision/signal_dets/<camera>.json, ref_<camera>.jpg (the reference frame) and
preview_<camera>.jpg (boxes drawn, for a visual check).

  python scripts/stage2/rv34_signal_detect.py --sets Set_11 Set_14 Set_28 --device 0
"""

import argparse
import json
from collections import defaultdict

import cv2
import numpy as np

import rv_common as R

TRAFFIC_LIGHT = 9            # COCO class id
MIN_SUPPORT = 0.4            # share of sampled frames in which a head must be detected
MERGE_PX = 14                # detections whose centres are this close (reference pixels) are the same head


def shift_to_ref(frame, ref_gray, scale=0.25):
    a = cv2.resize(ref_gray, None, fx=scale, fy=scale).astype(np.float32)
    b = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale).astype(np.float32)
    (sx, sy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    return (sx / scale, sy / scale) if resp > 0.05 else (0.0, 0.0)


def sample_frames(path, n):
    cap = cv2.VideoCapture(str(path))
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, max(0, tot - 1), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(f)
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--questions", default="results/revision/questions_dev.jsonl",
                    help="any question file listing clips of these cameras (only used to find videos)")
    ap.add_argument("--clips_per_camera", type=int, default=6)
    ap.add_argument("--frames_per_clip", type=int, default=4)
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    from ultralytics import YOLO

    B = R.base_dir(args.base_dir)
    qp = B / args.questions if not args.questions.startswith("/") else args.questions
    rows = R.load_questions(qp)
    odir = R.out_dir(B, "signal_dets")
    model = YOLO(args.model)
    for cam in args.sets:
        clips = sorted({r["video_file_path"] for r in rows if r["set"] == cam})
        paths = [p for p in (R.find_video_path(B, cam, c) for c in clips) if p]
        if not paths:
            print(f"{cam}: no videos found, skipped")
            continue
        pick = [paths[i] for i in np.linspace(0, len(paths) - 1, min(args.clips_per_camera, len(paths))).astype(int)]
        frames = [f for p in pick for f in sample_frames(p, args.frames_per_clip)]
        ref = frames[0]
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        dets = []                                       # (frame index, x1, y1, x2, y2, conf) in reference pixels
        for k, f in enumerate(frames):
            dx, dy = shift_to_ref(f, ref_gray)
            res = model.predict(f, classes=[TRAFFIC_LIGHT], conf=args.conf, imgsz=args.imgsz,
                                device=args.device, verbose=False)[0]
            for (x1, y1, x2, y2), c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                dets.append((k, x1 - dx, y1 - dy, x2 - dx, y2 - dy, float(c)))
        # greedy clustering by centre distance, strongest detections first
        clusters = []
        for d in sorted(dets, key=lambda d: -d[5]):
            cx, cy = (d[1] + d[3]) / 2, (d[2] + d[4]) / 2
            for cl in clusters:
                if np.hypot(cx - cl["cx"], cy - cl["cy"]) <= MERGE_PX:
                    cl["members"].append(d)
                    break
            else:
                clusters.append({"cx": cx, "cy": cy, "members": [d]})
        heads = []
        for cl in clusters:
            m = np.array([d[1:5] for d in cl["members"]])
            support = len({d[0] for d in cl["members"]}) / len(frames)
            if support >= MIN_SUPPORT:
                x1, y1, x2, y2 = np.median(m, 0)
                heads.append({"box": [int(x1), int(y1), int(x2), int(y2)], "support": round(support, 2),
                              "conf": round(float(np.mean([d[5] for d in cl["members"]])), 2)})
        heads.sort(key=lambda h: (h["box"][0], h["box"][1]))
        for i, h in enumerate(heads):
            h["name"] = f"signal {i + 1}"
        cv2.imwrite(str(odir / f"ref_{cam}.jpg"), ref)
        prev = ref.copy()
        for h in heads:
            x1, y1, x2, y2 = h["box"]
            cv2.rectangle(prev, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(prev, f"{h['name']} {h['support']}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imwrite(str(odir / f"preview_{cam}.jpg"), prev)
        json.dump({"camera": cam, "ref": f"ref_{cam}.jpg", "frames": len(frames), "clips": len(pick),
                   "raw_detections": len(dets), "heads": heads},
                  open(odir / f"{cam}.json", "w"), indent=1)
        print(f"{cam}: {len(frames)} frames from {len(pick)} clips, {len(dets)} detections -> {len(heads)} heads "
              + str([(h['name'], h['box'], h['support']) for h in heads]), flush=True)


if __name__ == "__main__":
    main()
