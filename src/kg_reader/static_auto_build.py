"""
static_auto_build -- turn the AUTOMATIC static drafts (server rv35 -> static_auto/<cam>.json) into clean static
facts, and link cameras that film the SAME LOCATION so they share their static facts. No human, CPU only.

Cleaning rules (from the 40-question held-out check, NOTES.md 2026-11-16):
  - VLM lines that claim an ABSENCE ("no visible ...", "none") are dropped: the 3B model invents them.
  - detector counts are unreliable (8 palm trees for 2): a count is stated only if <= COUNT_MAX, else "several".
  - the old pixel road-marking fact (perception records) is added when a camera has one.
Location linking: cameras whose reference frames match geometrically (ORB features + RANSAC homography on the
upper, static part of the image) with >= MIN_INLIERS inliers are the same location; facts are merged per location.

  python static_auto_build.py            # prints the groups and the merged facts per camera
"""

import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import paths

HERE = Path(__file__).parent
COUNT_MAX = 3
MIN_INLIERS = 25          # dev: same place 53, different places 6-7 (SIFT, full frame)
ABSENCE = re.compile(r"\bno\b|\bnone\b|not visible|\bwithout\b|\bn/a\b", re.I)


def ref_frame(cam):
    for p in (HERE / "signal_dets" / f"ref_{cam}.jpg", HERE / f"ref_{cam}.jpg"):
        if p.exists():
            return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None


def same_place_score(a, b):
    """Inlier count of a homography between two reference frames (SIFT + ratio test + RANSAC on the whole
    frame, CLAHE to even out day vs dusk). ORB failed across day / dusk (2 inliers for the same place)."""
    clahe = cv2.createCLAHE(3.0, (8, 8))
    prep = lambda g: clahe.apply(cv2.resize(g, (960, 540)))
    sift = cv2.SIFT_create(5000)
    ka, da = sift.detectAndCompute(prep(a), None)
    kb, db = sift.detectAndCompute(prep(b), None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return 0
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [x for x, y in (p for p in m if len(p) == 2) if x.distance < 0.75 * y.distance]
    if len(good) < 8:
        return 0
    src = np.float32([ka[g.queryIdx].pt for g in good])
    dst = np.float32([kb[g.trainIdx].pt for g in good])
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    return int(mask.sum()) if mask is not None else 0


def location_groups(cams):
    refs = {c: ref_frame(c) for c in cams}
    parent = {c: c for c in cams}

    def root(c):
        while parent[c] != c:
            c = parent[c]
        return c
    scores = {}
    for a, b in combinations(cams, 2):
        if refs[a] is None or refs[b] is None:
            continue
        s = scores[(a, b)] = same_place_score(refs[a], refs[b])
        if s >= MIN_INLIERS:
            parent[root(b)] = root(a)
    groups = {}
    for c in cams:
        groups.setdefault(root(c), []).append(c)
    return list(groups.values()), scores


def pixel_marking(cam, data_dir=paths.PERCEPTION_ALL):
    vals, n = Counter(), 0
    for f in data_dir.glob(f"{cam}__*.json"):
        n += 1
        v = json.load(open(f)).get("pixel", {}).get("road_marking")
        if v:
            vals[v] += 1
    # only a marking seen in most clips of the camera (Set_28: "white line" in 2 of 101 clips is noise)
    if vals and vals.most_common(1)[0][1] >= 0.5 * n:
        return vals.most_common(1)[0][0]
    return None


DAY_BRIGHT = 140          # whole-frame mean brightness of daylight clips (dev: Set_11 ~180, Set_14 ~160, Set_28 dusk <= 120)


def pixel_facade(cam, data_dir=paths.PERCEPTION_ALL):
    """Facade colour of the fixed building region (right side, upper middle: stsg.config SET_BUILDING_ROI) from
    DAYLIGHT clips only (dusk turns grey walls beige: Set_28 'sandy-beige' vs Set_11 'olive-gray', same place).
    Added back 2026-11-18: the automatic static layer had lost it (only R1 carried it)."""
    vals, n = Counter(), 0
    for f in data_dir.glob(f"{cam}__*.json"):
        px = json.load(open(f)).get("pixel", {})
        if px.get("mean_brightness", 0) < DAY_BRIGHT:
            continue
        n += 1
        if px.get("facade_colour"):
            vals[px["facade_colour"]] += 1
    if vals and vals.most_common(1)[0][1] >= 0.5 * n:
        return vals.most_common(1)[0][0]
    return None


def camera_facts(cam):
    p = HERE / "static_auto" / f"{cam}.json"
    if not p.exists():
        return []
    d = json.load(open(p))
    out = []
    for det in d.get("detections", []):
        n = det["count"]
        how = (f"{n}" if n <= COUNT_MAX else "several") if n > 1 else "one"
        out.append((det["object"], f"{det['object']}: {how} ({det['where']})"))
    for line in d.get("vlm_lines", []):
        key, _, val = line.partition(":")
        if val.strip() and not ABSENCE.search(val):
            out.append((key.strip().lower(), f"{key.strip()}: {val.strip()}"))
    pm = pixel_marking(cam)
    if pm:
        out.append(("road marking (pixel)", f"road marking: {pm}"))
    pf = pixel_facade(cam)
    if pf:
        out.append(("facade colour (pixel)",
                    f"building facade colour, buildings on the right side of the view: about {pf} (pixel estimate)"))
    return out


def merged_facts(cams):
    """Facts of a location: union over its cameras. Detector lines: the first camera's line per object.
    Description lines with the same item are combined ("buildings: A; B"), so no camera's detail is lost."""
    det, desc, order = {}, {}, []
    for c in cams:
        for key, line in camera_facts(c):
            if ":" in line and key not in det and key not in desc:
                order.append(key)
            item, _, val = line.partition(":")
            if re.search(r"\(\w+, (near|far|middle distance)\)$", line) or key in ("road marking (pixel)", "facade colour (pixel)"):
                det.setdefault(key, line)
            else:
                vals = desc.setdefault(key, [item.strip(), []])[1]
                if val.strip() not in vals:
                    vals.append(val.strip())
    out = []
    for k in order:
        if k in det:
            out.append(det[k])
        elif k in desc:
            out.append(f"{desc[k][0]}: " + "; ".join(desc[k][1]))
    return out


def auto_static(cam, cams_known=None):
    cams = cams_known or sorted(p.stem for p in (HERE / "static_auto").glob("Set_*.json"))
    groups, _ = location_groups(cams)
    group = next((g for g in groups if cam in g), [cam])
    return group, merged_facts(group)


if __name__ == "__main__":
    cams = sorted(p.stem for p in (HERE / "static_auto").glob("Set_*.json"))
    groups, scores = location_groups(cams)
    print("same-place inliers:", scores)
    print("locations:", groups)
    for g in groups:
        print(f"\n== location {g}")
        print("\n".join("  " + l for l in merged_facts(g)))
