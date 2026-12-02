"""
Per-clip perception: detector-free agent tracks + whole-clip pixel measurements.

Output is a plain JSON-serialisable dict (the "perception record"), cached once
per clip and independent of any question. graph.py turns it into the STSG.

Record layout:
  video, set, width, height, native_fps, n_frames, duration, sample_fps, n_sampled_frames
  tracks: {track_id: {"cls": str, "obs": [[t, x1, y1, x2, y2, area], ...]}}   (coords normalised)
  pixel: {facade_colour, facade_colour_family, facade_source, glare_coverage, road_marking,
          mean_brightness, glare_fraction, road_specular_fraction,
          vegetation_fraction, vegetation_centre_fraction}

Static facts are measured on the clip's median background (moving agents removed);
facade colour falls back to a vote over the least-glared frames when the
background ROI itself is overexposed.
"""

from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np

from . import config as C
from .motion import track_motion

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kg"))
from kg_features import (  # noqa: E402
    extract_dominant_color, color_name_to_family, classify_road_marking, extract_frames,
)


def _roi(img, roi):
    h, w = img.shape[:2]
    return img[int(roi[1] * h):int(roi[3] * h), int(roi[0] * w):int(roi[2] * w)]


def illumination_stats(frames):
    """Mean brightness (V) and fraction of sun-saturated pixels."""
    vs = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[:, :, 2] for f in frames]
    return float(np.mean([v.mean() for v in vs])), float(np.mean([(v >= C.GLARE_V).mean() for v in vs]))


def road_specular_fraction(img):
    """Bright, low-saturation pixels in the lower-centre road region. A weak
    wet-surface proxy (standing water mirrors the sky); stated as a
    measurement, never as a wet/dry verdict on its own."""
    hsv = cv2.cvtColor(_roi(img, (0.2, 0.6, 0.8, 1.0)), cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 200) & (hsv[:, :, 1] < 40)).mean())


def vegetation_fraction(img, roi=(0.0, 0.0, 1.0, 1.0)):
    hsv = cv2.cvtColor(_roi(img, roi), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return float(((h >= 30) & (h <= 90) & (s >= 50) & (v >= 40)).mean())


def facade_colour(bg, frames, roi):
    c = extract_dominant_color(bg, roi=roi)
    if c not in ("unknown", "overexposed"):
        return c, "background", 0.0
    # background ROI washed out: vote over the frames with the least glare in the ROI
    def glare(f):
        return (cv2.cvtColor(_roi(f, roi), cv2.COLOR_BGR2HSV)[:, :, 2] >= C.GLARE_V).mean()
    ranked = sorted(frames, key=glare)[:5]
    votes = [x for x in (extract_dominant_color(f, roi=roi) for f in ranked)
             if x not in ("unknown", "overexposed")]
    if not votes:
        return None, "none", 1.0
    return Counter(votes).most_common(1)[0][0], "least_glare_frames", round(1 - len(votes) / len(ranked), 2)


def pixel_features(video_path, set_name="default"):
    """Static facts at FULL resolution (the colour/marking extractors were tuned
    on 1920x1080): median background over STATIC_FRAMES frames spread across
    the whole clip."""
    imgs = extract_frames(str(video_path), num_frames=C.STATIC_FRAMES)
    if not imgs:
        return {}, None
    bg = np.median(np.stack(imgs), axis=0).astype(np.uint8)
    roi = C.SET_BUILDING_ROI.get(set_name, C.SET_BUILDING_ROI["default"])
    colour, source, glare_cov = facade_colour(bg, imgs, roi)
    mean_v, glare = illumination_stats(imgs)
    out = {
        "facade_source": source,
        "glare_coverage": glare_cov,
        "mean_brightness": round(mean_v, 1),
        "glare_fraction": round(glare, 4),
        "road_specular_fraction": round(road_specular_fraction(bg), 4),
        "vegetation_fraction": round(vegetation_fraction(bg), 4),
        "vegetation_centre_fraction": round(vegetation_fraction(bg, (0.3, 0.1, 0.7, 0.6)), 4),
    }
    if colour:
        out["facade_colour"] = colour
        out["facade_colour_family"] = color_name_to_family(colour)
    marking = classify_road_marking(bg)
    if marking != "none":
        out["road_marking"] = marking
    return out, bg


def perceive_clip(video_path, set_name="default", save_background=None):
    rec, _, _ = track_motion(video_path)
    rec["video"] = str(video_path)
    rec["set"] = set_name
    rec["tracker"] = "pixel_motion"
    rec["pixel"], bg = pixel_features(video_path, set_name)
    if save_background and bg is not None:
        cv2.imwrite(str(save_background), bg)
    return rec
