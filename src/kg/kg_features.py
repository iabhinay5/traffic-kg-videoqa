"""
Shared pixel-level KG feature extractors.

Single source of truth for the CPU-only, non-neural feature extraction used
to build the per-clip knowledge graph — previously duplicated between
graphrag_eval_v3.py and ablation_study.py.

hsv_to_color_name / color_name_to_family / extract_dominant_color were
byte-for-byte identical logic in both files (only whitespace/comment
differences) — no behaviour change here.

classify_road_marking() DID diverge: ablation_study.py had a more capable
4-quadrant classifier (distinguishing "keep-clear box" / "white X marking" /
"white line" / "white marking", 5 classes incl. "none") that was never
ported into graphrag_eval_v3.py, which kept a simpler single-contour,
aspect-ratio-only version (3 classes: "none" / "keep-clear box" /
"white marking"). Condition C of the ablation (66.0%) was built with the
5-class version; the "Full KG v3" system / condition D (39.0%) was built
with the 3-class version — i.e. the C-to-D ablation step changed two things
at once (added YOLO AND downgraded road-marking detection), not one. This
module standardises on the 5-class version for both callers going forward.
"""

import cv2
import numpy as np


def hsv_to_color_name(h, s, v):
    if v < 50:
        return "dark"
    if v > 220 and s < 30:
        return "overexposed"
    if s < 30:
        if v > 200: return "white"
        if v > 130: return "light-gray"
        if v > 80:  return "gray"
        return "dark-gray"
    # Desaturated green/teal = olive-gray building (morning light on concrete)
    if 60 <= h <= 120 and s < 55 and v > 80:
        return "olive-gray"
    if 40 <= s < 150 and 15 <= h <= 70 and v > 80:
        return "sandy-beige"
    if h < 10 or h > 170: return "red"
    if 10 <= h < 25:  return "orange"
    if 25 <= h < 35:  return "yellow-orange"
    if 35 <= h < 50:  return "yellow"
    if 50 <= h < 85:  return "yellow-green"
    if 85 <= h < 105: return "green"
    if 105 <= h < 125: return "teal"
    if 125 <= h < 145: return "blue"
    if 145 <= h < 160: return "indigo"
    if 160 <= h <= 170: return "purple"
    return "unknown"


def color_name_to_family(name):
    earth_tones = {"beige", "tan", "olive-gray", "taupe", "greige", "concrete", "earthy",
                   "stone", "muted", "softly", "khaki", "buff", "cream", "light-brown",
                   "sandy-beige", "yellow-orange", "warm"}
    grays = {"gray", "grey", "dark-gray", "light-gray", "charcoal", "slate", "ashen"}
    whites = {"white", "pale", "bright", "silver"}
    browns = {"brown", "bronze", "ochre", "sienna", "rust", "tan"}
    if name in earth_tones: return "EARTH_TONE"
    if name in grays:       return "GRAY"
    if name in whites:      return "WHITE"
    if name in browns:      return "BROWN"
    return "OTHER"


def extract_dominant_color(frame, roi=(0.55, 0.28, 1.0, 0.62)):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    region = frame[y1:y2, x1:x2]
    if region.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0].flatten(), hsv[:, :, 1].flatten(), hsv[:, :, 2].flatten()
    mask = (V <= 220) & ~((H > 85) & (H < 135) & (S > 70))
    if mask.sum() < 50:
        return "overexposed"
    return hsv_to_color_name(H[mask].mean(), S[mask].mean(), V[mask].mean())


def classify_road_marking(frame):
    """5-class road-marking classifier (none / keep-clear box / white X
    marking / white line / white marking) via quadrant-fill analysis, with
    an aspect-ratio fallback for markings that don't fill full quadrants."""
    h, w = frame.shape[:2]
    roi = frame[int(0.55 * h):int(0.85 * h), int(0.3 * w):int(0.7 * w)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    if thresh.mean() / 255 < 0.02:
        return "none"
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "none"
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < 200:
        return "none"
    rh, rw = roi.shape[:2]
    if rw > 0 and rh > 0:
        q_tl = thresh[:rh // 2, :rw // 2].mean()
        q_tr = thresh[:rh // 2, rw // 2:].mean()
        q_bl = thresh[rh // 2:, :rw // 2].mean()
        q_br = thresh[rh // 2:, rw // 2:].mean()
        filled = sum(1 for q in [q_tl, q_tr, q_bl, q_br] if q > 30)
        if filled >= 3:
            return "keep-clear box"
        if filled == 2:
            if (q_tl > 30 and q_br > 30) or (q_tr > 30 and q_bl > 30):
                return "white X marking"
            return "white line"
    x, y, cw, ch = cv2.boundingRect(largest)
    aspect = cw / ch if ch > 0 else 0
    if area > (roi.shape[0] * roi.shape[1] * 0.05) and 0.8 < aspect < 1.2:
        return "keep-clear box"
    return "white marking"


def extract_frames(video_path, num_frames=8):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return []
    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    return frames
