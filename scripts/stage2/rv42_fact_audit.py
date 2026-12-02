"""
rv42 — manual audit of the extracted graph facts (supervisor point 4) + automatic consistency check.

make   samples clips from the test + held-out cameras (never dev), copies each clip's video
       (re-encoded to H.264 if ffmpeg is available, so browsers can play it) and whole-clip
       background image into results/revision/fact_audit/, and writes one page per annotator,
       audit_<name>.html. The first --overlap clips go to both annotators (inter-annotator
       agreement); the rest are split between them. For each clip the auditor
         - marks every listed fact Correct / Wrong / Can't tell        -> precision per fact type
         - answers three recall questions from the video itself        -> missed events
           (vehicles reaching the foreground, any vehicle stopping, most vehicles in the centre lane at once)
       Also writes consistency.json: facade colour per camera over ALL built clips (one building per
       camera, so the colour should not vary).
score  reads audit_<name>.csv files (+ optional audit_ADJ.csv resolving disagreements) and reports
       human-human agreement on the shared clips, per-fact-type precision on the gold labels and
       recall-question agreement with the graph.

  python scripts/stage2/rv42_fact_audit.py make --n_clips 60 --overlap 20 --annotators Abhinay Anwar
  python scripts/stage2/rv42_fact_audit.py score
  python scripts/stage2/rv42_fact_audit.py boxes      # re-render audited clips with labelled boxes + clock (media_v2/)
"""

import argparse
import csv
import json
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import rv_common as R
from stsg.graph import load_graph

MAX_EVENTS = 4


def clip_facts(G):
    facts = []

    def attr(n, rel):
        return next((v for r, v in G.nodes[n]["attrs"] if r == rel), None) if n in G else None
    if "facade" in G:
        facts.append(("facade_colour", f"The building facade colour is {attr('facade', 'has_colour')}"))
    if "road_marking" in G:
        facts.append(("road_marking", f"The painted marking in the central lane near the camera is a "
                                      f"{attr('road_marking', 'marking_type')}"))
    else:
        facts.append(("road_marking", "There is no painted marking in the central lane near the camera"))
    if "vegetation" in G:
        facts.append(("vegetation", "Trees or plants are visible near the road centre" if
                      attr("vegetation", "present_near_road_centre") else
                      "No trees or plants near the road centre"))
    if "scene:illumination" in G:
        facts.append(("time_of_day", f"Lighting: {attr('scene:illumination', 'time_of_day')}, "
                                     f"glare {attr('scene:illumination', 'glare_level')}"))
    evs = sorted((d["t"], n) for n, d in G.nodes(data=True) if d.get("ntype") == "Event"
                 and d["kind"] in ("enters", "approaches_camera", "stops") and not
                 (d["kind"] == "enters" and d.get("zone") == "background"))
    for t, n in evs[:MAX_EVENTS]:
        d = G.nodes[n]
        who = G.nodes[d["agent"]]["cls"].replace("_", " ")
        what = {"enters": f"enters the {d.get('zone')}", "approaches_camera": "approaches the camera",
                "stops": "is stopped"}[d["kind"]]
        span = f"{d['t']:.1f}s" if d.get("t_end") is None else f"{d['t']:.1f}-{d['t_end']:.1f}s"
        facts.append((f"event_{d['kind']}", f"A {who} {what} at {span} (track {d['agent'].split(':')[1]})"))
    cnt = attr("agg:count:vehicle", "distinct_count")
    if cnt is not None:
        facts.append(("vehicle_count", f"Number of distinct moving vehicles in the clip: {cnt}"))
    return facts


def graph_recall_answers(G):
    fg = {G.nodes[n]["agent"] for n, d in G.nodes(data=True) if d.get("ntype") == "Event"
          and d["kind"] == "enters" and d.get("zone") == "foreground"
          and G.nodes[d["agent"]]["cls"] in ("vehicle", "large_vehicle")}
    stops = any(d.get("kind") == "stops" for _, d in G.nodes(data=True))
    mx = next((v for r, v in G.nodes["agg:max_in:centre"]["attrs"] if r == "max_simultaneous_vehicles"), None) \
        if "agg:max_in:centre" in G else None
    return {"n_vehicles_reach_foreground": len(fg), "any_vehicle_stops": int(stops), "max_centre_lane": mx}


# overlay colours: midground starts at the yellow line, foreground at the red line, the centre band
# lies between the two cyan lines (ffmpeg colour names / OpenCV BGR)
_LINES = {"midground": ("yellow", (0, 255, 255)), "foreground": ("red", (0, 0, 255)), "lane": ("cyan", (255, 255, 0))}


def _boundaries(geo):
    """[(kind, orientation, position, start)] in normalised coordinates, from a camera's calibration."""
    if not geo:
        return []
    depth = {n: lo for n, lo, _ in geo["depth"]}
    far = geo["road_far_y"]
    out = [("midground", "h", depth["midground"], 0.0), ("foreground", "h", depth["foreground"], 0.0)]
    out += [("lane", "v", lo, far) for n, lo, _ in geo["lateral"] if n in ("centre", "right")]
    return out


def _overlay_filters(geo):
    f = []
    for kind, o, pos, start in _boundaries(geo):
        col = _LINES[kind][0]
        if o == "h":
            f.append(f"drawbox=x=0:y=ih*{pos:.4f}:w=iw:h=4:color={col}@0.9:t=4")
        else:
            f.append(f"drawbox=x=iw*{pos:.4f}:y=ih*{start:.4f}:w=4:h=ih*{1 - start:.4f}:color={col}@0.9:t=4")
    return f


def _draw_lines(src, dst, geo):
    import cv2
    img = cv2.imread(str(src))
    if img is None:
        return
    h, w = img.shape[:2]
    for kind, o, pos, start in _boundaries(geo):
        col = _LINES[kind][1]
        if o == "h":
            cv2.line(img, (0, int(pos * h)), (w, int(pos * h)), col, 3)
        else:
            cv2.line(img, (int(pos * w), int(start * h)), (int(pos * w), h), col, 3)
    cv2.imwrite(str(dst), img)


# Boxed videos (added 2026-11-09 after annotator feedback: with many vehicles moving, a fact like
# "A vehicle enters the foreground at 4.2s (track 3)" did not say WHICH vehicle). Each vehicle a fact
# names gets a labelled box ("T3"), and a clock shows the time. Facts and fact ids are unchanged.
_BOX_COLS = [(255, 0, 255), (0, 165, 255), (0, 255, 0), (255, 128, 0), (255, 255, 255), (128, 0, 255)]  # BGR


def _fact_tracks(G):
    import re
    out = []
    for _, s in clip_facts(G):
        m = re.search(r"\(track ([^)]+)\)", s)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out


def _box_at(obs, t, max_gap=0.45):
    """Linear interpolation of [t, x1, y1, x2, y2, ...] observations; None outside the track's span."""
    if not obs or t < obs[0][0] - 0.1 or t > obs[-1][0] + 0.1:
        return None
    for a, b in zip(obs, obs[1:]):
        if a[0] <= t <= b[0]:
            if b[0] - a[0] > max_gap:
                return None
            w = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
            return [a[i] + w * (b[i] - a[i]) for i in range(1, 5)]
    near = min(obs, key=lambda o: abs(o[0] - t))
    return near[1:5]


def render_boxed(src, dst, geo, tracks):
    """tracks: {label: obs}. Writes an H.264 mp4 (via ffmpeg) with lines, boxes and a clock."""
    import cv2
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = Path(str(dst) + ".tmp.mp4")
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    th = max(2, w // 480)
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = i / fps
        for kind, o, pos, start in _boundaries(geo):
            col = _LINES[kind][1]
            if o == "h":
                cv2.line(fr, (0, int(pos * h)), (w, int(pos * h)), col, th)
            else:
                cv2.line(fr, (int(pos * w), int(start * h)), (int(pos * w), h), col, th)
        for j, (lab, obs) in enumerate(tracks.items()):
            b = _box_at(obs, t)
            if b is None:
                continue
            col = _BOX_COLS[j % len(_BOX_COLS)]
            x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
            cv2.rectangle(fr, (x1, y1), (x2, y2), col, th + 1)
            txt = f"T{lab}"
            (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * w / 1920, 2)
            cv2.rectangle(fr, (x1, max(0, y1 - tht - 12)), (x1 + tw + 10, max(tht + 12, y1)), col, -1)
            cv2.putText(fr, txt, (x1 + 5, max(tht + 6, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * w / 1920,
                        (0, 0, 0), 2, cv2.LINE_AA)
        clock = f"{t:4.1f} s"
        sc = 2.0 * w / 1920
        (tw, tht), _ = cv2.getTextSize(clock, cv2.FONT_HERSHEY_SIMPLEX, sc, 4)
        cv2.rectangle(fr, (10, 10), (30 + tw, 30 + tht), (0, 0, 0), -1)
        cv2.putText(fr, clock, (20, 20 + tht), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 4, cv2.LINE_AA)
        out.write(fr)
        i += 1
    cap.release()
    out.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp), "-an", "-vf", "scale=1280:-2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", str(dst)], check=False)
        tmp.unlink(missing_ok=True)
    else:
        tmp.replace(dst)


def boxes(B, only=None, all_tracks=False):
    """Re-render the audited clips (assignment.json) into fact_audit/media_v2/{key}_zb.mp4.
    all_tracks: diagnostic, box EVERY perception track and stationary agent (label = id + class)
    into fact_audit/media_all/{key}_all.mp4, to see what the tracker found vs what the facts use."""
    od = B / "results" / "revision" / "fact_audit"
    gdir = B / "results" / "revision" / "stsg" / "graphs"
    pdir = B / "results" / "revision" / "stsg" / "perception"
    mdir = od / ("media_all" if all_tracks else "media_v2")
    mdir.mkdir(exist_ok=True)
    keys = sorted(only) if only else sorted(json.load(open(od / "assignment.json")))   # --only may name dev clips (diagnostics)
    for n, k in enumerate(keys, 1):
        G = load_graph(gdir / f"{k}.json")
        cam, clip = k.split("__", 1)
        src = R.find_video_path(B, cam, clip + ".mp4")
        cal = R.load_calibration(B, cam) or {}
        per = json.load(open(pdir / f"{k}.json")) if (pdir / f"{k}.json").exists() else {"tracks": {}}
        stat = (cal.get("stationary") or {}).get(k, [])
        tracks = {}
        labels = _fact_tracks(G)
        if all_tracks:
            labels = sorted(per["tracks"], key=lambda x: int(x) if str(x).isdigit() else 0) +                 [f"s{i + 1}" for i in range(len(stat))]
        for lab in labels:
            if lab.startswith("s") and lab[1:].isdigit() and int(lab[1:]) <= len(stat):
                b = stat[int(lab[1:]) - 1]
                dur = per.get("duration", 10.0)     # one point per 0.2 s: _box_at treats longer gaps as a lost track
                tracks[lab] = [[round(i * 0.2, 2)] + list(b[:4]) for i in range(int(dur / 0.2) + 1)]
            elif lab in per["tracks"]:
                tracks[lab] = sorted(per["tracks"][lab]["obs"])
        missing = [lab for lab in _fact_tracks(G) if lab not in tracks]
        if all_tracks:
            cls = {t: (per["tracks"][t].get("cls", "?") if t in per["tracks"] else "stat")[:3] for t in tracks}
            tracks = {f"{t} {cls[t]}": o for t, o in tracks.items()}
        render_boxed(src, mdir / f"{k}_{'all' if all_tracks else 'zb'}.mp4", cal.get("geometry"), tracks)
        print(f"[{n}/{len(keys)}] {k}: boxes {list(tracks)}" + (f"  MISSING {missing}" if missing else ""), flush=True)
    print("->", mdir)


def pages(od):
    """Rebuild audit_<name>.html from the existing pages with the current template, pointing the videos
    at media_v2/ (boxed). Same clips, fact ids and storage key, so saved progress is kept."""
    import re
    tpl = (Path(__file__).resolve().parent / "templates" / "audit_facts.html").read_text(encoding="utf-8")
    for f in sorted(Path(od).glob("audit_*.html")):
        old = f.read_text(encoding="utf-8")
        clips = json.loads(re.search(r"const CLIPS = (.*?);\n", old).group(1))
        sid = re.search(r'const KEY = "([^"]+)"', old).group(1)
        who = re.search(r'st.who = "([^"]*)"', old).group(1)
        for c in clips:
            c["video"] = f"media_v2/{c['key']}_zb.mp4"
        f.write_text(tpl.replace("__CLIPS__", json.dumps(clips).replace("</", "<\\/"))
                        .replace("__ANNOTATOR__", who).replace("__SAMPLE_ID__", sid), encoding="utf-8")
        print(f"{f.name}: {len(clips)} clips, key {sid}")


def make(B, n_clips, seed, overlap, annotators):
    gdir = B / "results" / "revision" / "stsg" / "graphs"
    bdir = B / "results" / "revision" / "stsg" / "background"
    od = R.out_dir(B, "fact_audit")
    media = od / "media"
    media.mkdir(exist_ok=True)
    # audit the cameras results are reported on (test + held-out eval), never the dev cameras tuned on
    dev = set(R.SPLITS["dev"])
    keys = sorted(p.stem for p in gdir.glob("*.json") if p.stem.split("__")[0] not in dev)
    if not keys:
        raise SystemExit(f"no graphs in {gdir} — run rv02 first")

    # automatic consistency check over every built clip
    per_cam = defaultdict(Counter)
    for k in keys:
        G = load_graph(gdir / f"{k}.json")
        col = next((v for r, v in G.nodes["facade"]["attrs"] if r == "has_colour"), None) if "facade" in G else None
        per_cam[k.split("__")[0]][col or "none"] += 1
    cons = {cam: {"n": sum(c.values()), "majority": c.most_common(1)[0][0],
                  "majority_share": round(c.most_common(1)[0][1] / sum(c.values()), 3), "all": dict(c)}
            for cam, c in per_cam.items()}
    json.dump(cons, open(od / "consistency.json", "w"), indent=1)
    print("facade colour consistency per camera:", {c: v["majority_share"] for c, v in cons.items()})

    rng = random.Random(seed)
    sample = rng.sample(keys, min(n_clips, len(keys)))
    have_ffmpeg = shutil.which("ffmpeg") is not None
    clips, truth = [], []
    for k in sample:
        G = load_graph(gdir / f"{k}.json")
        cam, clip = k.split("__", 1)
        src = R.find_video_path(B, cam, clip + ".mp4")
        if not src:
            continue
        # the zone / lane boundaries the graph uses are drawn on the video and the background image,
        # so an auditor can check "enters the foreground" or "centre lane" by eye
        cal = R.load_calibration(B, cam)
        geo = cal.get("geometry") if cal else None
        dst = media / f"{k}_z.mp4"
        if not dst.exists():
            if have_ffmpeg:
                vf = ",".join(_overlay_filters(geo)) or "null"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-an", "-vf", vf, "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", "-crf", "26", str(dst)], check=False)
            if not dst.exists():
                shutil.copy(src, dst)
        if (bdir / f"{k}.jpg").exists():
            _draw_lines(bdir / f"{k}.jpg", media / f"{k}_z.jpg", geo)
        facts = clip_facts(G)
        clips.append({"key": k, "video": f"media/{k}_z.mp4", "bg": f"media/{k}_z.jpg",
                      "facts": [{"id": f"{k}#{i}", "type": t, "text": s} for i, (t, s) in enumerate(facts)]})
        truth.append({"key": k, **graph_recall_answers(G)})
    json.dump(truth, open(od / "graph_recall_answers.json", "w"), indent=1)

    # first `overlap` clips (random order) to everyone, the rest dealt out in turn
    assign = {c["key"]: (list(annotators) if i < overlap else [annotators[(i - overlap) % len(annotators)]])
              for i, c in enumerate(clips)}
    json.dump(assign, open(od / "assignment.json", "w"), indent=1)
    if (od / "audit.html").exists():
        (od / "audit.html").unlink()       # superseded single-page version
    tpl = (Path(__file__).resolve().parent / "templates" / "audit_facts.html").read_text(encoding="utf-8")
    for name in annotators:
        mine = sorted((c for c in clips if name in assign[c["key"]]), key=lambda c: c["key"])
        (od / f"audit_{name}.html").write_text(
            tpl.replace("__CLIPS__", json.dumps(mine).replace("</", "<\\/"))
               .replace("__ANNOTATOR__", name)
               .replace("__SAMPLE_ID__", f"udvqa-audit-{seed}-{len(clips)}-{name}"), encoding="utf-8")
        print(f"  audit_{name}.html: {len(mine)} clips, {sum(len(c['facts']) for c in mine)} facts")
    print(f"{len(clips)} clips ({overlap} shared) -> {od} (ffmpeg re-encode: {have_ffmpeg}). "
          f"Copy the whole fact_audit/ folder; each annotator opens their own page.")


def _label(v):
    return int(v) if v in ("1", "0", "-1") else None


def score(B):
    od = B / "results" / "revision" / "fact_audit"
    files = [f for f in sorted(od.glob("audit_*.csv")) if f.stem != "audit_ADJ"]
    if not files:
        raise SystemExit(f"no audit_<name>.csv in {od}")
    truth = {t["key"]: t for t in json.load(open(od / "graph_recall_answers.json"))}
    facts = defaultdict(dict)       # fact_id -> {annotator: 1 / 0 / -1}
    ftype = {}
    recall = defaultdict(dict)      # (clip, question) -> {annotator: value}
    for f in files:
        who = f.stem[len("audit_"):]
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["kind"] == "fact" and _label(r["value"]) is not None:
                facts[r["fact_id"]][who] = _label(r["value"])
                ftype[r["fact_id"]] = r["fact_type"]
            elif r["kind"] == "recall" and r["value"] != "":
                recall[(r["key"], r["fact_type"])][who] = float(r["value"])
    adj = {}
    if (od / "audit_ADJ.csv").exists():
        adj = {r["fact_id"]: _label(r["value"]) for r in csv.DictReader(open(od / "audit_ADJ.csv", encoding="utf-8"))
               if r["kind"] == "fact" and _label(r["value"]) in (0, 1)}

    # human-human agreement on facts both annotators decided
    pairs = [tuple(v.values()) for v in facts.values() if len(v) >= 2 and all(x in (0, 1) for x in v.values())]
    rep = {"annotators": [f.stem[len("audit_"):] for f in files],
           "human_human": {"n_facts_both_decided": len(pairs),
                           "raw_agreement": round(sum(a == b for a, b, *_ in pairs) / len(pairs), 3) if pairs else None}}
    if pairs and len({p[0] for p in pairs} | {p[1] for p in pairs}) > 1:
        from sklearn.metrics import cohen_kappa_score
        rep["human_human"]["kappa"] = round(float(cohen_kappa_score([p[0] for p in pairs], [p[1] for p in pairs])), 3)

    # gold: single label, agreed label, or adjudicated label; "can't tell" and unresolved disagreements excluded
    gold, unresolved = {}, []
    for fid, v in facts.items():
        dec = {x for x in v.values() if x in (0, 1)}
        if fid in adj:
            gold[fid] = adj[fid]
        elif len(dec) == 1:
            gold[fid] = dec.pop()
        elif len(dec) == 2:
            unresolved.append(fid)
    prec = defaultdict(lambda: [0, 0])
    for fid, g in gold.items():
        prec[ftype[fid]][0] += g
        prec[ftype[fid]][1] += 1
    rep["gold"] = {"n": len(gold), "unresolved_disagreements": len(unresolved),
                   "cant_tell_only": sum(1 for v in facts.values() if set(v.values()) == {-1})}
    rep["precision_by_fact_type"] = {t: {"n": n, "precision": round(c / n, 3)} for t, (c, n) in sorted(prec.items())}
    rep["precision_all"] = round(sum(c for c, _ in prec.values()) / max(1, sum(n for _, n in prec.values())), 3)

    # recall questions: human answer (mean of annotators on shared clips) vs graph
    rec = defaultdict(list)
    rec_hh = defaultdict(list)
    for (key, q), v in recall.items():
        g = truth.get(key, {}).get(q)
        if g is None:
            continue
        vals = list(v.values())
        rec[q].append((sum(vals) / len(vals), float(g)))
        if len(vals) >= 2:
            rec_hh[q].append(vals[0] == vals[1])
    rep["recall_questions"] = {
        q: {"n_clips": len(v), "exact_match": round(sum(h == g for h, g in v) / len(v), 3),
            "mean_abs_error": round(sum(abs(h - g) for h, g in v) / len(v), 3),
            "human_mean": round(sum(h for h, _ in v) / len(v), 2), "graph_mean": round(sum(g for _, g in v) / len(v), 2),
            "human_human_exact_agreement": round(sum(rec_hh[q]) / len(rec_hh[q]), 3) if rec_hh[q] else None}
        for q, v in rec.items() if v}
    if unresolved:
        with open(od / "disagreements.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["key", "kind", "fact_type", "fact_id", "value"])
            for fid in sorted(unresolved):
                w.writerow([fid.split("#")[0], "fact", ftype[fid], fid, ""])
        print(f"{len(unresolved)} disagreements -> disagreements.csv; fill 'value' (1/0) together, save as audit_ADJ.csv")
    json.dump(rep, open(od / "audit_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "score", "boxes", "pages"])
    ap.add_argument("--audit_dir", help="pages: folder with the audit_<name>.html files")
    ap.add_argument("--all_tracks", action="store_true", help="boxes: draw every track (diagnostic)")
    ap.add_argument("--only", nargs="*", help="boxes: only these clip keys")
    ap.add_argument("--base_dir")
    ap.add_argument("--n_clips", type=int, default=60)
    ap.add_argument("--overlap", type=int, default=20, help="clips labelled by every annotator (agreement)")
    ap.add_argument("--annotators", nargs="+", default=["A1", "A2"])
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    if args.mode == "make":
        make(B, args.n_clips, args.seed, args.overlap, args.annotators)
    elif args.mode == "pages":
        pages(args.audit_dir or B / "results" / "revision" / "fact_audit")
    elif args.mode == "boxes":
        boxes(B, args.only, args.all_tracks)
    else:
        score(B)


if __name__ == "__main__":
    main()
