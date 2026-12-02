"""
rv28 — data for the local KG demo page (motion-based STSG vs detector-based STSG on the same clips).

For each clip: runs the detector + filters (rv27.compare_clip, also writes the side-by-side video),
turns the kept detector tracks into a perception record (5 fps, same layout as the motion tracker's)
and builds a second graph with the SAME frozen graph code (stsg.graph.build_stsg, same calibration,
no motion-only stationary agents: the detector sees parked vehicles itself). Exports both graphs,
the clip's real questions and what retrieval would send the VLM from each graph.

Clips: by default one per camera in --cams, never a fact-audit clip (showing an annotator the facts
of a clip they label would bias the audit). Per camera, the eligible clip whose number of motion
tracks is closest to the camera's 75th percentile (a typical busy clip), fixed rule.

  python scripts/stage2/rv28_kg_demo.py --cams Set_02 Set_34 Set_32 Set_09 Set_14
writes results/revision/kg_demo/{data.js, media/*.mp4}
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

import rv_common as R
from rv27_detector_compare import compare_clip, TRACKER_YAML
from rv42_fact_audit import boxes as motion_boxes
from stsg.graph import build_stsg, load_graph
from stsg.retrieve import retrieve

DET2STSG = {"person": "person_or_cyclist", "bicycle": "person_or_cyclist", "car": "vehicle",
            "motorcycle": "vehicle", "bus": "large_vehicle", "train": "large_vehicle", "truck": "large_vehicle"}
SAMPLE_FPS = 5


def pick_clips(B, cams):
    sdir = B / "results" / "revision" / "stsg"
    audit = set(json.load(open(B / "results" / "revision" / "fact_audit" / "assignment.json")))
    out = []
    for cam in cams:
        cand = []
        for p in sorted((sdir / "perception").glob(f"{cam}__*.json")):
            if p.stem in audit or not (sdir / "graphs" / f"{p.stem}.json").exists():
                continue
            n = sum(len(t["obs"]) >= 3 for t in json.load(open(p))["tracks"].values())
            cand.append((n, p.stem))
        if not cand:
            print(f"{cam}: no eligible clip")
            continue
        target = np.percentile([n for n, _ in cand], 75)
        out.append(min(cand, key=lambda c: (abs(c[0] - target), c[1]))[1])
    return out


def all_questions(B):
    rows, seen = [], set()
    srcs = [R.default_test_csv(B)] + sorted((B / "results" / "revision").glob("questions_*.jsonl"))
    for p in srcs:
        if not Path(p).exists():
            continue
        for r in R.load_questions(p):
            key = (str(r.get("question_id")), r.get("set"))
            if key not in seen:
                seen.add(key)
                rows.append(r)
    return rows


def det_record(per_motion, per_frame, verdict, cls, fps):
    stride = max(1, int(round(fps / SAMPLE_FPS)))
    tracks = {}
    for i in sorted(per_frame):
        if i % stride:
            continue
        for tid, _, box, s in per_frame[i]:
            if verdict.get(tid) != "keep":
                continue
            tr = tracks.setdefault(str(tid), {"cls": DET2STSG[cls[tid]], "det_cls": cls[tid], "obs": []})
            tr["obs"].append([round(i / fps, 3)] + [round(float(v), 4) for v in box] + [round(s, 3)])
    rec = {k: v for k, v in per_motion.items() if k != "tracks"}
    rec["tracks"] = tracks
    rec["tracker"] = "yolo11x + BoT-SORT (filtered)"
    return rec


def graph_json(G):
    def clean(v):
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    nodes = [{"id": n, **{k: clean(v) for k, v in d.items()}} for n, d in G.nodes(data=True)]
    edges = [{"s": u, "t": v, "rel": k, **{a: clean(b) for a, b in d.items()}} for u, v, k, d in G.edges(keys=True, data=True)]
    return {"nodes": nodes, "edges": edges}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--cams", nargs="+", default=["Set_02", "Set_34", "Set_32", "Set_09", "Set_14"])
    ap.add_argument("--only", nargs="*", help="explicit clip keys instead of --cams")
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    sdir = B / "results" / "revision" / "stsg"
    ddir = B / "results" / "revision" / "kg_demo"
    (ddir / "media").mkdir(parents=True, exist_ok=True)
    cdir = B / "results" / "revision" / "fact_audit" / "compare"
    cdir.mkdir(parents=True, exist_ok=True)
    tyaml = cdir / "botsort_2s.yaml"
    tyaml.write_text(TRACKER_YAML)
    keys = args.only or pick_clips(B, args.cams)
    print("clips:", keys, flush=True)
    motion_boxes(B, [k for k in keys if not (B / "results/revision/fact_audit/media_all" / f"{k}_all.mp4").exists()],
                 all_tracks=True) if keys else None
    qs = all_questions(B)
    demo = {"model": args.model, "clips": []}
    for k in keys:
        cam = k.split("__")[0]
        per_frame, verdict, cls, fps, fix, cal = compare_clip(B, k, args.model, args.conf, args.imgsz, args.device,
                                                              tyaml, cdir)
        per_m = json.load(open(sdir / "perception" / f"{k}.json"))
        G_m = load_graph(sdir / "graphs" / f"{k}.json")
        rec_d = det_record(per_m, per_frame, verdict, cls, fps)
        G_d = build_stsg(rec_d, calib=cal.get("geometry"), stationary=None)
        mine = [r for r in qs if R.clip_key(r["set"], r["video_file_path"]) == k]
        qrows = []
        for r in mine:
            q = r["question"]
            qrows.append({"qtype": r.get("qtype", ""), "question": q, "answer": r.get("actual_answer", ""),
                          "ctx_motion": retrieve(G_m, q).text or "", "ctx_detector": retrieve(G_d, q).text or ""})
        shutil.copy(cdir / f"{k}_cmp.mp4", ddir / "media" / f"{k}.mp4")
        split = next((s for s, cams in R.SPLITS.items() if cam in cams and s in ("dev", "test_morning", "eval_afternoon", "eval_evening")), "")
        demo["clips"].append({
            "key": k, "split": split, "video": f"media/{k}.mp4", "duration": per_m.get("duration", 10.0),
            "removed": dict(Counter(v for v in verdict.values() if v not in ("keep", "short"))),
            "motion": {"graph": graph_json(G_m), "n_tracks": len(per_m["tracks"])},
            "detector": {"graph": graph_json(G_d), "n_tracks": len(rec_d["tracks"])},
            "questions": qrows})
        print(f"{k} [{split}]: motion graph {G_m.number_of_nodes()}n/{G_m.number_of_edges()}e, "
              f"detector graph {G_d.number_of_nodes()}n/{G_d.number_of_edges()}e, {len(qrows)} questions", flush=True)
    (ddir / "data.js").write_text("window.DEMO = " + json.dumps(demo) + ";\n", encoding="utf-8")
    print("->", ddir)


if __name__ == "__main__":
    main()
