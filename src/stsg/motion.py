"""
Detector-free agent tracking from pixel motion (replaces YOLO + ByteTrack).

  1. background  per-pixel median over frames sampled across the WHOLE clip
                 (moving agents vanish from it; also used for the static facts)
  2. foreground  |frame - background| above a threshold, ignoring pixels that are
                 sun-saturated in either image (glare flicker is not motion)
  3. blobs       morphological clean-up + connected components
  4. tracking    Hungarian matching on 1 - IoU, with a centroid-distance fallback
                 for small, fast blobs; tracks survive a few missed samples
  5. class       coarse, from blob geometry over the track's life:
                 person_or_cyclist (tall and narrow) / large_vehicle / vehicle

Limitations (disclosed in the paper): an agent that is stationary for most of
the clip is absorbed into the background; touching agents can merge into one
blob; classes are geometric, not semantic.
"""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import config as C


def read_frames(video_path, sample_fps, width=C.MOTION_WIDTH):
    cap = cv2.VideoCapture(str(video_path))
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(round(native_fps / sample_fps)))
    scale = width / W if W > width else 1.0
    frames, idx = [], 0
    while True:
        if not cap.grab():
            break
        if idx % stride == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            if scale != 1.0:
                f = cv2.resize(f, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
            frames.append((idx / native_fps, f))
        idx += 1
    cap.release()
    n_frames = n_frames if n_frames > 0 else idx
    meta = {"width": W, "height": H, "native_fps": native_fps, "n_frames": n_frames,
            "duration": round(n_frames / native_fps, 3), "sample_fps": sample_fps}
    return frames, meta


def background_median(frames, max_frames=C.BG_MAX_FRAMES):
    imgs = [f for _, f in frames]
    if len(imgs) > max_frames:
        imgs = [imgs[i] for i in np.linspace(0, len(imgs) - 1, max_frames, dtype=int)]
    return np.median(np.stack(imgs), axis=0).astype(np.uint8)


_K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def foreground_blobs(frame, bg, bg_sat):
    diff = cv2.absdiff(frame, bg).max(axis=2)
    sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2] >= C.GLARE_V
    mask = (diff >= C.FG_DIFF_THRESHOLD) & ~sat & ~bg_sat
    mask = mask.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K_OPEN)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K_CLOSE)
    h, w = mask.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < C.MIN_BLOB_AREA * h * w:
            continue
        boxes.append([x / w, y / h, (x + bw) / w, (y + bh) / h, area / (h * w)])
    return boxes


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


class IoUTracker:
    def __init__(self):
        self.next_id = 1
        self.active = {}     # id -> {"box", "missed"}
        self.obs = {}        # id -> [[t, x1, y1, x2, y2, area], ...]

    def update(self, t, boxes):
        ids = list(self.active)
        if ids and boxes:
            cost = np.ones((len(ids), len(boxes)))
            for i, tid in enumerate(ids):
                pb = self.active[tid]["box"]
                for j, b in enumerate(boxes):
                    iou = _iou(pb, b)
                    if iou >= C.TRACK_MIN_IOU:
                        cost[i, j] = 1 - iou
                    else:
                        (px, py), (cx, cy) = _centre(pb), _centre(b)
                        if np.hypot(px - cx, py - cy) <= C.TRACK_MAX_JUMP:
                            cost[i, j] = 0.99   # admissible but worse than any overlap
            rows, cols = linear_sum_assignment(cost)
            pairs = [(ids[r], c) for r, c in zip(rows, cols) if cost[r, c] < 1.0]
        else:
            pairs = []
        matched_t, matched_b = {p[0] for p in pairs}, {p[1] for p in pairs}
        for tid, j in pairs:
            self.active[tid] = {"box": boxes[j], "missed": 0}
            self.obs[tid].append([round(t, 3)] + [round(v, 4) for v in boxes[j]])
        for tid in ids:
            if tid not in matched_t:
                self.active[tid]["missed"] += 1
                if self.active[tid]["missed"] > C.TRACK_MAX_MISSED:
                    del self.active[tid]
        for j, b in enumerate(boxes):
            if j not in matched_b:
                tid = self.next_id
                self.next_id += 1
                self.active[tid] = {"box": b, "missed": 0}
                self.obs[tid] = [[round(t, 3)] + [round(v, 4) for v in b]]


def classify_track(obs, frame_w, frame_h):
    a = np.asarray(obs)
    w_px = np.median((a[:, 3] - a[:, 1]) * frame_w)
    h_px = np.median((a[:, 4] - a[:, 2]) * frame_h)
    area = np.median(a[:, 5])
    if w_px > 0 and h_px / w_px >= C.PERSON_ASPECT and area < C.LARGE_VEHICLE_AREA:
        return "person_or_cyclist"
    if area >= C.LARGE_VEHICLE_AREA:
        return "large_vehicle"
    return "vehicle"


def track_motion(video_path, sample_fps=C.SAMPLE_FPS):
    frames, meta = read_frames(video_path, sample_fps)
    if not frames:
        return {**meta, "tracks": {}, "n_sampled_frames": 0}, None, []
    bg = background_median(frames)
    bg_sat = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)[:, :, 2] >= C.GLARE_V
    fh, fw = bg.shape[:2]
    tr = IoUTracker()
    for t, f in frames:
        tr.update(t, foreground_blobs(f, bg, bg_sat))
    tracks = {}
    for tid, obs in tr.obs.items():
        # perception record layout: [t, x1, y1, x2, y2, score]; score = blob area fraction
        tracks[str(tid)] = {"cls": classify_track(obs, fw, fh), "obs": obs}
    return {**meta, "tracks": tracks, "n_sampled_frames": len(frames)}, bg, frames
