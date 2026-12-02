"""
rv05 — dev-only per-clip numbers for threshold choices (no QA, no test sets).

For every dev clip: mean brightness, the fraction of the road region where the clip background
differs from the camera background (how well the camera background fits this clip), and the
number of stationary agents found. Writes results/revision/stsg/dev_stats.csv and prints a
per-camera summary.

  python scripts/stage2/rv05_dev_stats.py
"""

import argparse
import csv
import json

import cv2
import numpy as np

import rv_common as R
from stsg.calibrate import changed_fraction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    sd = B / "results" / "revision" / "stsg"
    rows = []
    for s in R.SPLITS["dev"]:
        cal = R.load_calibration(B, s)
        cam = cv2.imread(str(sd / "camera" / f"{s}_bg.jpg"))
        far = cal["geometry"]["road_far_y"] if cal and cal.get("geometry") else 0.5
        for p in sorted((sd / "perception").glob(f"{s}__*.json")):
            rec = json.load(open(p))
            bg = cv2.imread(str(sd / "background" / f"{p.stem}.jpg"))
            rows.append({"clip": p.stem, "set": s,
                         "mean_brightness": rec.get("pixel", {}).get("mean_brightness"),
                         "glare_fraction": rec.get("pixel", {}).get("glare_fraction"),
                         "changed_fraction": round(changed_fraction(bg, cam, far), 4)
                         if bg is not None and cam is not None else "",
                         "n_stationary": len(cal.get("stationary", {}).get(p.stem, [])) if cal else "",
                         "n_tracks": len(rec.get("tracks", {}))})
    out = sd / "dev_stats.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in R.SPLITS["dev"]:
        r = [x for x in rows if x["set"] == s]
        def q(k):
            v = np.array([x[k] for x in r if x[k] not in ("", None)], float)
            return "n/a" if not len(v) else " ".join(f"{p}%={np.percentile(v, p):.3g}" for p in (0, 10, 50, 90, 100))
        print(f"{s} ({len(r)} clips)\n  brightness  {q('mean_brightness')}\n  changed     {q('changed_fraction')}"
              f"\n  stationary  {q('n_stationary')}\n  tracks      {q('n_tracks')}")
    print("->", out)


if __name__ == "__main__":
    main()
