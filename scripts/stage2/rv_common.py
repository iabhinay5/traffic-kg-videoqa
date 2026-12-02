"""
Shared helpers for the revision (rv*) scripts.

Data root: --base_dir or the CAPSTONE_BASE env var (the server's
/path/to/data_root). Code may live anywhere.
All revision outputs go under $CAPSTONE_BASE/results/revision/ — never into
results/sync_for_report/ (the old paper's numbers).
"""

import csv
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "src" / "kg"))


def base_dir(arg=None):
    b = arg or os.environ.get("CAPSTONE_BASE")
    if not b:
        sys.exit("ERROR: set CAPSTONE_BASE (export CAPSTONE_BASE=/path/to/data_root) "
                 "or pass --base_dir")
    p = Path(b)
    if not p.exists():
        sys.exit(f"ERROR: data root does not exist: {p}")
    return p


def out_dir(base, *parts):
    d = Path(base) / "results" / "revision" / Path(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def guard_output(path):
    if "sync_for_report" in str(Path(path).resolve()):
        sys.exit("REFUSING to write into results/sync_for_report/ (old paper numbers).")


_VIDEO_INDEX = {}


def find_video_path(base, set_name, clip_name):
    """Same lookup order as graphrag_eval_v3.find_video_path (blurred copy first),
    but with a one-off index instead of an rglob per call."""
    root = Path(base) / "data" / "videos"
    if root not in _VIDEO_INDEX:
        idx = {}
        for p in root.rglob("*.mp4"):
            idx.setdefault(p.name, []).append(str(p))
        _VIDEO_INDEX[root] = idx
    idx = _VIDEO_INDEX[root]
    clip_name = Path(clip_name).name
    for name in (clip_name.replace(".mp4", "_blurred.mp4"), clip_name):
        for p in idx.get(name, []):
            if set_name in p:
                return p
    return None


def load_questions(path):
    """Question list as dicts with question_id, video_file_path, set, qtype,
    question, actual_answer. Accepts the old overall_judged.csv layout or a
    JSONL with the same keys."""
    path = Path(path)
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return list(csv.DictReader(open(path, encoding="utf-8")))


def default_test_csv(base):
    return Path(base) / "results" / "sync_for_report" / "overall_judged.csv"


# ── Per-camera calibration (stsg/calibrate.py) ─────────────────────────────
MIN_CLIPS_FOR_CAMERA_BG = 8   # fewer clips than this: no camera background, no stationary agents


def calibrate_cameras(base, sets, tag=""):
    """Calibrate every camera set from ALL its cached perception records and
    backgrounds (no labels). Writes stsg/camera<tag>/<set>.json (+ <set>_bg.jpg)."""
    import cv2
    from stsg.calibrate import road_geometry, camera_background, stationary_agents
    sd = Path(base) / "results" / "revision" / "stsg"
    cdir = out_dir(base, "stsg", "camera" + tag)
    out = {}
    for s in sorted(set(sets)):
        ppaths = sorted((sd / ("perception" + tag)).glob(f"{s}__*.json"))
        recs = {p.stem: json.load(open(p)) for p in ppaths}
        geo = road_geometry(recs.values())
        cal = {"set": s, "n_clips": len(recs), "geometry": geo, "stationary": {}}
        bgs = {k: cv2.imread(str(sd / ("background" + tag) / f"{k}.jpg")) for k in recs}
        bgs = {k: v for k, v in bgs.items() if v is not None}
        if geo and len(bgs) >= MIN_CLIPS_FOR_CAMERA_BG:
            cam = camera_background(list(bgs.values()))
            cv2.imwrite(str(cdir / f"{s}_bg.jpg"), cam)
            cal["stationary"] = {k: stationary_agents(b, cam, geo["road_far_y"]) for k, b in bgs.items()}
        json.dump(cal, open(cdir / f"{s}.json", "w"), indent=1)
        n_st = sum(len(v) for v in cal["stationary"].values())
        print(f"  camera {s}: {len(recs)} clips, road far-y={geo['road_far_y'] if geo else None}, "
              f"stationary agents found={n_st}", flush=True)
        out[s] = cal
    return out


def load_calibration(base, set_name, tag=""):
    p = Path(base) / "results" / "revision" / "stsg" / ("camera" + tag) / f"{set_name}.json"
    return json.load(open(p)) if p.exists() else None


def build_graph_for(rec, cal, key, **kw):
    """build_stsg with this clip's calibration (geometry + stationary agents), if any."""
    from stsg.graph import build_stsg
    geo = cal.get("geometry") if cal else None
    st = cal.get("stationary", {}).get(key) if cal else None
    return build_stsg(rec, calib=geo, stationary=st, **kw)


# ── Data splits (by camera set; times from the annotation file names) ──────
# test_morning is the old paper's exact 4,058-question list (default_test_csv), never tuned on.
SPLITS = {
    "test_morning": ["Set_26", "Set_30", "Set_33", "Set_34", "Set_35"],
    # dev = three cameras. Set_11 (Morning6) was the first dev camera; Set_14 (9:30 am; rule: smallest
    # morning-hours archive among unused sets) was added after a graph-only check on test showed one
    # camera did not cover the test cameras; Set_28 (rule: smallest archive among unused sets with
    # >= 40 foreground/approach questions, by question-text count only) was added because Set_14 has
    # none of those templates. Disclosed in the paper.
    "dev": ["Set_11", "Set_14", "Set_28"],
    "heldout_afternoon": ["Set_19", "Set_01", "Set_02", "Set_12", "Set_03", "Set_20"],  # 12:08-2:37 pm
    "heldout_evening": ["Set_08", "Set_09", "Set_10", "Set_21", "Set_31", "Set_32"],
    # VLM evaluation subsets of the held-out conditions (videos downloaded). Selection rule fixed
    # in advance, independent of content: the two smallest dataset archives of each condition.
    "eval_afternoon": ["Set_20", "Set_02"],
    "eval_evening": ["Set_09", "Set_32"],
    # question text only (router ablation training); never evaluated on
    "router_pool": ["Set_07", "Set_15", "Set_16", "Set_17", "Set_18",          # 9:30-11:30 am
                    "Set_04", "Set_05", "Set_06", "Set_13", "Set_22", "Set_23", "Set_24", "Set_25",
                    "Set_27", "Set_29"],                                                 # time unknown
}


def load_annotations(base, sets):
    """UDVideoQA annotation JSONL rows for the given camera sets, in the same
    layout as the test CSV. Several sets ship two near-identical files with
    different `index` values, so rows are de-duplicated on (set, clip, question).
    Rows whose category does not map to one of the five reasoning types
    (e.g. "Temporal Ordering", "Hypothetical") are dropped and counted."""
    from collections import Counter
    from stsg.router import normalise_label
    rows, seen, dropped = [], set(), Counter()
    for s in sets:
        for f in sorted((Path(base) / "data" / "raw" / "capstone_annotations" / s).glob("*.jsonl")):
            for line in open(f, encoding="utf-8"):
                if not line.strip():
                    continue
                d = json.loads(line)
                clip = Path(d.get("video_file_path", "")).name
                key = (s, clip, d.get("question", "").strip().lower())
                if key in seen:
                    continue
                seen.add(key)
                qt = normalise_label(d.get("category"))
                if qt is None:
                    dropped[str(d.get("category"))] += 1
                    continue
                rows.append({"question_id": str(d.get("index", "")), "video_file_path": clip, "set": s,
                             "qtype": qt, "question": d.get("question", ""),
                             "actual_answer": d.get("answer", ""), "sub_category": d.get("sub-category", "")})
    return rows, dropped


def clip_key(set_name, video_file_path):
    return f"{set_name}__{Path(video_file_path).name.replace('.mp4', '')}"
