"""
rv03 — intrinsic check: how often does the graph ITSELF answer templated
closed-form questions correctly? No VLM, no judge, no human labels: the graph's
yes/no is compared with the polarity of the ground-truth answer.

Scores per template: accuracy, the majority-answer baseline, and BALANCED accuracy
(mean of yes-recall and no-recall; a constant answer scores 0.5). Sweeps optimise
the mean balanced accuracy over templates, so trivial templates (day/night) cannot
dominate the choice.

Use on the DEV split to set config.py thresholds (--sweep_motion, --sweep), then freeze.
Running it on the test split afterwards is a measurement only.

  python scripts/stage2/rv03_graph_check.py --questions results/revision/questions_dev.jsonl
  python scripts/stage2/rv03_graph_check.py --questions results/revision/questions_dev.jsonl --sweep_motion
  python scripts/stage2/rv03_graph_check.py --questions results/revision/questions_dev.jsonl --sweep
  python scripts/stage2/rv03_graph_check.py                      # morning test (after freezing)
"""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import rv_common as R
from stsg import config as C
from stsg.calibrate import road_geometry
from stsg.closed_form import graph_answer, polarity
from stsg.graph import build_stsg, load_graph


def score(rows, graphs):
    conf = defaultdict(lambda: defaultdict(int))     # template -> (gt, pred) -> n
    for r in rows:
        G = graphs.get(R.clip_key(r["set"], r["video_file_path"]))
        if G is None:
            continue
        ga, tmpl = graph_answer(G, r["question"])
        gt = polarity(r["actual_answer"], r["question"])
        if ga is None or gt is None:
            continue
        conf[tmpl][(gt, ga)] += 1
    out, bals = {}, []
    for t, c in sorted(conf.items()):
        n = sum(c.values())
        acc = (c[(1, 1)] + c[(-1, -1)]) / n
        n_yes, n_no = c[(1, 1)] + c[(1, -1)], c[(-1, -1)] + c[(-1, 1)]
        recalls = [x for x in ((c[(1, 1)] / n_yes) if n_yes else None,
                               (c[(-1, -1)] / n_no) if n_no else None) if x is not None]
        bal = sum(recalls) / len(recalls)
        if n_yes and n_no:          # balanced accuracy is only meaningful with both answers present
            bals.append(bal)
        out[t] = {"n": n, "gt_yes": n_yes, "gt_no": n_no, "graph_acc": round(acc, 3),
                  "majority_baseline": round(max(n_yes, n_no) / n, 3), "balanced_acc": round(bal, 3)}
    tot = sum(sum(c.values()) for c in conf.values())
    hit = sum(c[(1, 1)] + c[(-1, -1)] for c in conf.values())
    out["_all"] = {"n": tot, "graph_acc": round(hit / max(1, tot), 3),
                   "mean_balanced_acc": round(sum(bals) / len(bals), 3) if bals else None}
    return out


def calibrated_graphs(recs, cams):
    """Rebuild graphs in memory: per-camera geometry recomputed from the given records
    (so DEPTH_FRACTIONS / motion changes take effect), stationary agents from the
    cached camera calibration."""
    by_set = defaultdict(dict)
    for k, r in recs.items():
        by_set[k.split("__")[0]][k] = r
    graphs = {}
    for s, rs in by_set.items():
        geo = road_geometry(rs.values())
        st = (cams.get(s) or {}).get("stationary", {})
        for k, r in rs.items():
            graphs[k] = build_stsg(r, calib=geo, stationary=st.get(k))
    return graphs


def _row(params, res):
    return {**params, **{k: v["balanced_acc"] for k, v in res.items() if k != "_all"},
            "mean_bal": res["_all"]["mean_balanced_acc"], "acc_all": res["_all"]["graph_acc"], "n": res["_all"]["n"]}


def _finish(B, results, name, hint):
    results.sort(key=lambda r: -(r["mean_bal"] or 0))
    out = R.out_dir(B, "stsg") / name
    json.dump(results, open(out, "w"), indent=1)
    print("\nTOP 5 (by mean balanced accuracy):", *results[:5], sep="\n")
    print("saved", out, "->", hint)


def sweep_motion(B, rows, pdir, cams):
    from stsg.motion import track_motion
    clips = {}
    for r in rows:
        k = R.clip_key(r["set"], r["video_file_path"])
        if k not in clips and (pdir / f"{k}.json").exists():
            clips[k] = r.get("video_abs") or R.find_video_path(B, r["set"], r["video_file_path"])
    cached = {k: json.load(open(pdir / f"{k}.json")) for k in clips}
    grid = {"diff": [25, 35, 45], "min_area": [0.0003, 0.0006, 0.0012]}
    orig = (C.FG_DIFF_THRESHOLD, C.MIN_BLOB_AREA)
    results = []
    for diff, area in itertools.product(*grid.values()):
        C.FG_DIFF_THRESHOLD, C.MIN_BLOB_AREA = diff, area
        recs = {}
        for k, vp in clips.items():
            if vp:
                rec, _, _ = track_motion(vp)
                rec.update({kk: cached[k][kk] for kk in ("pixel", "set", "video") if kk in cached[k]})
                recs[k] = rec
        results.append(_row({"fg_diff": diff, "min_blob_area": area}, score(rows, calibrated_graphs(recs, cams))))
        print(results[-1], flush=True)
    C.FG_DIFF_THRESHOLD, C.MIN_BLOB_AREA = orig
    _finish(B, results, "graph_check_sweep_motion_dev.json",
            "set FG_DIFF_THRESHOLD / MIN_BLOB_AREA in config.py, re-run rv02 --split dev, then --sweep")


def sweep_graph(B, rows, recs, cams):
    grid = {"depth_fractions": [(1 / 3, 2 / 3), (0.25, 0.6), (0.3, 0.7), (0.4, 0.75), (0.5, 0.8)],
            "persist": [1, 2, 3], "approach_dy": [0.05, 0.10, 0.15]}
    orig = (C.DEPTH_FRACTIONS, C.ZONE_PERSIST, C.APPROACH_DY)
    results = []
    for fr, persist, ady in itertools.product(*grid.values()):
        C.DEPTH_FRACTIONS, C.ZONE_PERSIST, C.APPROACH_DY = fr, persist, ady
        results.append(_row({"depth_fractions": [round(x, 3) for x in fr], "persist": persist, "approach_dy": ady},
                            score(rows, calibrated_graphs(recs, cams))))
        print(results[-1], flush=True)
    C.DEPTH_FRACTIONS, C.ZONE_PERSIST, C.APPROACH_DY = orig
    _finish(B, results, "graph_check_sweep_dev.json", "set these in config.py, re-run rv02 --graphs_only, then FREEZE")


def sweep_v3(B, rows, recs, cams):
    """v3 (detector) rules: report the whole 3x3x3 grid around the pre-declared defaults. Selection rule,
    fixed in advance: keep the defaults unless a grid point beats them by > 0.02 mean balanced accuracy."""
    grid = {"parked_max_move_h": [0.15, 0.25, 0.4], "stop_speed_h": [0.15, 0.25, 0.4],
            "entry_prior_s": [0.5, 1.0, 1.5]}
    orig = (C.PARKED_MAX_MOVE_H, C.STOP_SPEED_H, C.ENTRY_PRIOR_S)
    results = []
    for pm, sp, ep in itertools.product(*grid.values()):
        C.PARKED_MAX_MOVE_H, C.STOP_SPEED_H, C.ENTRY_PRIOR_S = pm, sp, ep
        res = score(rows, calibrated_graphs(recs, cams))
        results.append(_row({"parked_max_move_h": pm, "stop_speed_h": sp, "entry_prior_s": ep,
                             "default": (pm, sp, ep) == orig}, res))
        print(results[-1], flush=True)
    C.PARKED_MAX_MOVE_H, C.STOP_SPEED_H, C.ENTRY_PRIOR_S = orig
    _finish(B, results, "graph_check_sweep_v3_dev.json",
            "keep config.py defaults unless a row beats the default row by > 0.02 mean_bal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--sweep", action="store_true",
                    help="grid over depth fractions / zone persistence / approach threshold, "
                         "rebuilding graphs in memory from cached perception")
    ap.add_argument("--sweep_motion", action="store_true",
                    help="grid over motion-tracking thresholds; re-runs motion tracking on the dev videos")
    ap.add_argument("--sweep_v3", action="store_true",
                    help="grid over the v3 (detector) rules; use with --tag _det")
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    qpath = Path(args.questions) if args.questions else R.default_test_csv(B)
    if not qpath.is_absolute() and not qpath.exists():
        qpath = B / qpath
    rows = R.load_questions(qpath)
    pdir = B / "results" / "revision" / "stsg" / ("perception" + args.tag)
    gdir = B / "results" / "revision" / "stsg" / ("graphs" + args.tag)
    keys = {R.clip_key(r["set"], r["video_file_path"]) for r in rows}
    is_test = qpath.name != "questions_dev.jsonl"
    print(f"{len(rows)} questions, {len(keys)} clips ({'TEST — measurement only' if is_test else 'dev'})")

    if not (args.sweep or args.sweep_motion or args.sweep_v3):
        graphs = {k: load_graph(gdir / f"{k}.json") for k in keys if (gdir / f"{k}.json").exists()}
        res = score(rows, graphs)
        print(json.dumps(res, indent=1))
        per_cam = {}
        for s in sorted({r["set"] for r in rows}):
            rc = score([r for r in rows if r["set"] == s], graphs)
            per_cam[s] = {t: (v["balanced_acc"] if t != "_all" else v) for t, v in rc.items()}
            print(f"  {s}: " + ", ".join(f"{t} bal={v['balanced_acc']} (n={v['n']})"
                                       for t, v in rc.items() if t != "_all")
                  + f" | acc_all={rc['_all']['graph_acc']}")
        out = R.out_dir(B, "stsg") / f"graph_check_{qpath.stem}{args.tag}.json"
        json.dump({"current_config": res, "per_camera_balanced_acc": per_cam}, open(out, "w"), indent=1)
        print("saved", out)
        return

    if is_test:
        raise SystemExit("REFUSING to sweep on a test split. Sweep on questions_dev.jsonl only.")
    cams = {s: R.load_calibration(B, s, args.tag) for s in {k.split("__")[0] for k in keys}}
    if args.sweep_motion:
        return sweep_motion(B, rows, pdir, cams)
    recs = {k: json.load(open(pdir / f"{k}.json")) for k in keys if (pdir / f"{k}.json").exists()}
    print(f"perception records: {len(recs)}")
    if args.sweep_v3:
        if not args.tag:
            raise SystemExit("--sweep_v3 is for detector records: add --tag _det")
        return sweep_v3(B, rows, recs, cams)
    sweep_graph(B, rows, recs, cams)


if __name__ == "__main__":
    main()
