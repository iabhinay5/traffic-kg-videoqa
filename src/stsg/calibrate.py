"""
Per-camera self-calibration from the camera's own clips (no labels, no manual zones).

UDVideoQA cameras are fixed, so all clips of one camera set share a geometry:
  * road extent   where moving vehicles are ever seen: the far end of the road is a low
                  quantile of their bottom-edge y; the road's lateral extent is the spread of
                  their x positions. Depth zones (background / midground / foreground) and lanes
                  (left / centre / right) are fractions of that measured road.
  * camera background
                  per-pixel median of the clips' own median backgrounds. A vehicle that waits
                  through most of ONE clip is in that clip's background but not in most others,
                  so |clip background - camera background| on the road reveals stationary
                  vehicles that frame differencing cannot see.
Uses only pixels; legitimate on test cameras (the same way a background model is).
"""

import cv2
import numpy as np

from . import config as C


def road_geometry(records):
    """Depth / lateral bands from the moving vehicles of one camera's perception records."""
    by, cx = [], []
    for rec in records:
        for tr in rec.get("tracks", {}).values():
            if tr["cls"] not in C.VEHICLE_CLASSES or len(tr["obs"]) < C.MIN_TRACK_OBS:
                continue
            a = np.asarray(tr["obs"])
            if np.hypot(np.diff((a[:, 1] + a[:, 3]) / 2), np.diff(a[:, 4])).sum() < C.CALIB_MIN_PATH:
                continue    # only agents that actually move describe the road
            by.extend(a[:, 4])
            cx.extend((a[:, 1] + a[:, 3]) / 2)
    if len(by) < C.CALIB_MIN_POINTS:
        return None
    by, cx = np.asarray(by), np.asarray(cx)
    far = float(np.quantile(by, C.CALIB_QUANTILE))
    x0, x1 = (float(v) for v in np.quantile(cx, [C.CALIB_QUANTILE, 1 - C.CALIB_QUANTILE]))
    span = 1.0 - far
    f_mid, f_fg = C.DEPTH_FRACTIONS
    depth = [("background", 0.0, far + f_mid * span), ("midground", far + f_mid * span, far + f_fg * span),
             ("foreground", far + f_fg * span, 1.01)]
    w = (x1 - x0) / 3
    lateral = [("left", 0.0, x0 + w), ("centre", x0 + w, x0 + 2 * w), ("right", x0 + 2 * w, 1.01)]
    return {"road_far_y": round(far, 4), "road_x": [round(x0, 4), round(x1, 4)], "n_points": int(len(by)),
            "depth": [[n, round(lo, 4), round(hi, 4)] for n, lo, hi in depth],
            "lateral": [[n, round(lo, 4), round(hi, 4)] for n, lo, hi in lateral]}


def _small(img):
    h, w = img.shape[:2]
    s = C.MOTION_WIDTH / w if w > C.MOTION_WIDTH else 1.0
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s != 1.0 else img


def camera_background(clip_backgrounds):
    imgs = [_small(b) for b in clip_backgrounds if b is not None]
    return np.median(np.stack(imgs), axis=0).astype(np.uint8) if imgs else None


_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def _bg_diff(clip_bg, cam_bg):
    a, b = _small(clip_bg), cam_bg
    if a.shape != b.shape:
        a = cv2.resize(a, (b.shape[1], b.shape[0]))
    return a, cv2.absdiff(a, b).max(axis=2)


def changed_fraction(clip_bg, cam_bg, road_far_y):
    """Fraction of the road region (below the far end) where the clip background differs from the
    camera background. Large values mean the camera moved or the lighting changed."""
    _, diff = _bg_diff(clip_bg, cam_bg)
    return float((diff[int(road_far_y * diff.shape[0]):] >= C.STATIC_DIFF_THRESHOLD).mean())


def stationary_agents(clip_bg, cam_bg, road_far_y):
    """Vehicle-sized blobs present in this clip's background but not the camera's,
    below the far end of the road. Returns normalised [x1, y1, x2, y2, area] boxes;
    none when the camera background does not fit this clip (STATIC_MAX_CHANGED)."""
    if changed_fraction(clip_bg, cam_bg, road_far_y) > C.STATIC_MAX_CHANGED:
        return []
    a, diff = _bg_diff(clip_bg, cam_bg)
    b = cam_bg
    sat = (cv2.cvtColor(a, cv2.COLOR_BGR2HSV)[:, :, 2] >= C.GLARE_V) | \
          (cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[:, :, 2] >= C.GLARE_V)
    mask = ((diff >= C.STATIC_DIFF_THRESHOLD) & ~sat).astype(np.uint8) * 255
    h, w = mask.shape
    mask[: int(road_far_y * h), :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        frac = area / (h * w)
        if frac < C.MIN_BLOB_AREA or frac > C.LARGE_VEHICLE_AREA * 3:
            continue
        if area / (bw * bh) < 0.35:      # long thin strips are lighting edges, not vehicles
            continue
        out.append([round(x / w, 4), round(y / h, 4), round((x + bw) / w, 4), round((y + bh) / h, 4), round(frac, 5)])
    return out
