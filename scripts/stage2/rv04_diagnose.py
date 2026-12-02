"""
rv04 — look at what the graph got wrong on the DEV split (CPU, seconds).

  python scripts/stage2/rv04_diagnose.py --questions results/revision/questions_dev.jsonl

Writes results/revision/stsg/diag/:
  <key>.jpg    whole-clip background with zone boundaries, the marked area, the facade ROI, and every
               kept track's path (bottom-centre points; colour = class; label = id + first/last time)
  errors.csv   every closed-form dev question the graph answered wrongly, with the graph's events
  tracks.csv   per-track summary (class, life span, start/end position, displacement, area)
Refuses to run on anything but the dev split.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import rv_common as R
from stsg import config as C
from stsg.closed_form import graph_answer, polarity
from stsg.graph import MARKED_AREA, load_graph

COLOURS = {"vehicle": (0, 200, 255), "large_vehicle": (0, 0, 255), "person_or_cyclist": (255, 120, 0)}


def draw(bg, rec, set_name, cal=None, key=None):
    img = bg.copy()
    h, w = img.shape[:2]
    geo = (cal or {}).get("geometry")
    z = {"depth": geo["depth"], "lateral": geo["lateral"]} if geo else C.zones_for(set_name)
    if geo:
        cv2.line(img, (0, int(geo["road_far_y"] * h)), (w, int(geo["road_far_y"] * h)), (0, 255, 255), 1)
    for b in ((cal or {}).get("stationary") or {}).get(key, []):
        cv2.rectangle(img, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (0, 0, 255), 3)
        cv2.putText(img, "stationary", (int(b[0] * w), int(b[1] * h) - 6), 0, 0.7, (0, 0, 255), 2)
    for name, lo, _ in z["depth"][1:]:
        cv2.line(img, (0, int(lo * h)), (w, int(lo * h)), (255, 255, 255), 2)
        cv2.putText(img, name, (10, int(lo * h) + 28), 0, 0.9, (255, 255, 255), 2)
    for name, lo, _ in z["lateral"][1:]:
        cv2.line(img, (int(lo * w), 0), (int(lo * w), h), (200, 200, 200), 1)
    x1, y1, x2, y2 = MARKED_AREA
    cv2.rectangle(img, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 255, 0), 2)
    r = C.SET_BUILDING_ROI.get(set_name, C.SET_BUILDING_ROI["default"])
    cv2.rectangle(img, (int(r[0] * w), int(r[1] * h)), (int(r[2] * w), int(r[3] * h)), (255, 0, 255), 2)
    for tid, tr in rec["tracks"].items():
        obs = sorted(tr["obs"])
        if len(obs) < C.MIN_TRACK_OBS:
            continue
        pts = [(int((o[1] + o[3]) / 2 * w), int(o[4] * h)) for o in obs]
        col = COLOURS.get(tr["cls"], (255, 255, 255))
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, col, 3)
        cv2.circle(img, pts[0], 6, col, -1)
        cv2.putText(img, f"{tid} {obs[0][0]:.1f}-{obs[-1][0]:.1f}s", (pts[-1][0] + 6, pts[-1][1]), 0, 0.6, col, 2)
    return cv2.resize(img, (w // 2, h // 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--questions", default="results/revision/questions_dev.jsonl")
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    qpath = Path(args.questions) if Path(args.questions).is_absolute() else B / args.questions
    if qpath.name != "questions_dev.jsonl":
        raise SystemExit("diagnostics are for the dev split only")
    rows = R.load_questions(qpath)
    sd = B / "results" / "revision" / "stsg"
    od = R.out_dir(B, "stsg", "diag")

    keys = sorted({R.clip_key(r["set"], r["video_file_path"]) for r in rows})
    with open(od / "tracks.csv", "w", newline="", encoding="utf-8") as ft:
        wt = csv.writer(ft)
        wt.writerow(["clip", "track", "cls", "n_obs", "t_first", "t_last", "x_start", "y_start", "x_end", "y_end",
                     "path_length", "median_area"])
        for k in keys:
            pp = sd / "perception" / f"{k}.json"
            if not pp.exists():          # annotated clip whose video is not in the archive
                continue
            rec = json.load(open(pp))
            bg = cv2.imread(str(sd / "background" / f"{k}.jpg"))
            if bg is not None:
                s = rec.get("set", "default")
                cv2.imwrite(str(od / f"{k}.jpg"), draw(bg, rec, s, R.load_calibration(B, s), k))
            for tid, tr in rec["tracks"].items():
                a = np.asarray(sorted(tr["obs"]))
                cx, by = (a[:, 1] + a[:, 3]) / 2, a[:, 4]
                wt.writerow([k, tid, tr["cls"], len(a), a[0, 0], a[-1, 0], round(cx[0], 3), round(by[0], 3),
                             round(cx[-1], 3), round(by[-1], 3),
                             round(float(np.hypot(np.diff(cx), np.diff(by)).sum()), 3), round(float(np.median(a[:, 5])), 5)])

    n_err = 0
    with open(od / "errors.csv", "w", newline="", encoding="utf-8") as fe:
        we = csv.writer(fe)
        we.writerow(["clip", "template", "question", "ground_truth", "gt_polarity", "graph_polarity", "graph_events"])
        for r in rows:
            k = R.clip_key(r["set"], r["video_file_path"])
            gp = sd / "graphs" / f"{k}.json"
            if not gp.exists():
                continue
            G = load_graph(gp)
            ga, tmpl = graph_answer(G, r["question"])
            gt = polarity(r["actual_answer"], r["question"])
            if ga is None or gt is None or ga == gt:
                continue
            evs = sorted((d["t"], f"{G.nodes[d['agent']]['cls']}#{d['agent'].split(':')[1]} {d['kind']} "
                                  f"{d.get('zone') or ''} @{d['t']:g}" + (f"-{d['t_end']:g}" if d.get("t_end") else ""))
                         for _, d in G.nodes(data=True) if d.get("ntype") == "Event")
            we.writerow([k, tmpl, r["question"], r["actual_answer"], gt, ga, " | ".join(e for _, e in evs)])
            n_err += 1
    print(f"{len(keys)} overlays + tracks.csv + {n_err} wrong answers in errors.csv -> {od}")


if __name__ == "__main__":
    main()
