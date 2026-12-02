"""
scene_state -- per-clip facts about things that are not agents (2026-11-13, CPU):

  sky / weather   from the top SKY_FRAC of the frame, over a few frames: cloud cover (share of bright
                  unsaturated pixels), sky colour (median HSV), and "no rain visible" only when the sky is clear
  lamp candidates (for traffic-light / crossing-signal state) -- discovery step: pixels that are bright and
                  strongly red / green / amber in some frames and STAY AT THE SAME PLACE (lamps do not move,
                  tail lights do). Writes a crop sheet so a human can confirm which candidates are signals.

  python scene_state.py --clip Set_14__clip_001
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import paths

SKY_FRAC = 0.18           # top of the frame used as sky (all dev cameras have open sky there)


def frames(video, every_s=0.5):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(every_s * fps)))
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            yield i / fps, f
    cap.release()


def sky_facts(video):
    cloud, hsv_med, val = [], [], []
    for _, f in list(frames(video, 2.0)):
        sky = f[: int(SKY_FRAC * f.shape[0])]
        hsv = cv2.cvtColor(sky, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
        cloud.append(float(((hsv[:, 1] < 35) & (hsv[:, 2] > 175)).mean()))
        hsv_med.append(np.median(hsv, 0))
        val.append(float(hsv[:, 2].mean()))
    h, s, v = np.median(np.array(hsv_med), 0)
    c = float(np.median(cloud))
    if v < 60:
        colour = "dark (night)"
    elif 5 <= h <= 30 and s > 60:
        colour = "orange / yellow (sunset or sunrise)"
    elif 90 <= h <= 130 and s > 50:
        colour = "blue" if v > 150 else "dark blue (dusk)"
    else:
        colour = "pale / hazy"
    # Set_11 shows a few small clouds at 0.05-0.06 of the sky: still a clear day
    cover = "clear" if c < 0.03 else ("mostly clear, a few small clouds" if c < 0.12 else
                                      ("partly cloudy" if c < 0.30 else "cloudy / overcast"))
    facts = {"sky_colour": colour, "cloud_cover": cover, "cloud_fraction": round(c, 3), "sky_brightness": round(v)}
    if c < 0.12 and v >= 60:
        facts["weather"] = "clear weather, no rain visible"
    return facts


def lamp_candidates(video, out_jpg, top_n=12):
    """Persistent bright coloured spots: per pixel, share of frames in which it is lit red / green / amber."""
    acc, n, last = None, 0, None
    for _, f in frames(video, 0.5):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        lit = (s > 120) & (v > 200)
        red = lit & ((h < 8) | (h > 172))
        amber = lit & (h >= 12) & (h <= 28)
        green = lit & (h >= 55) & (h <= 95)
        if acc is None:
            acc = np.zeros(f.shape[:2] + (3,), np.float32)
        acc[..., 0] += red
        acc[..., 1] += amber
        acc[..., 2] += green
        n, last = n + 1, f
    share = acc / max(n, 1)
    # a lamp is lit for >= 10 % of the frames at a fixed pixel; moving tail lights smear thinly
    cand = (share.max(-1) >= 0.10).astype(np.uint8)
    cnt, lab, stats, cent = cv2.connectedComponentsWithStats(cv2.dilate(cand, np.ones((5, 5), np.uint8)))
    out = []
    for i in range(1, cnt):
        x, y, w, hh, area = stats[i]
        if area < 6 or area > 4000:
            continue
        m = lab == i
        col = ["red", "amber", "green"][int(np.argmax([share[..., k][m].mean() for k in range(3)]))]
        out.append({"x": int(x), "y": int(y), "w": int(w), "h": int(hh), "colour": col,
                    "lit_share": round(float(share.max(-1)[m].max()), 2)})
    out.sort(key=lambda d: -d["lit_share"])
    out = out[:top_n]
    tiles = []
    for k, d in enumerate(out):
        cx, cy = d["x"] + d["w"] // 2, d["y"] + d["h"] // 2
        c = last[max(0, cy - 40):cy + 40, max(0, cx - 40):cx + 40].copy()
        c = cv2.resize(c, (160, 160), interpolation=cv2.INTER_NEAREST)
        cv2.putText(c, f"{k} {d['colour']} ({cx},{cy})", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 0), 1)
        tiles.append(c)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out_jpg), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    return out


def lamp_colour(patch):
    """red / amber / green / dark for a small patch around a marked lamp (lower thresholds than discovery:
    the position is known, so a weaker glow counts)."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # daylight: a lit lamp is only moderately bright, so thresholds are lower than in the discovery step;
    # amber stops at hue 24 because sunlit foliage behind small heads sits at 26-35 (Set_11)
    # a lit lamp is the brightest COLOURED spot of its box: duller colours behind it (red shop awnings, Set_14)
    # fall below; grey sunlit pavement does not count because it is unsaturated
    sat = s > 50
    thr = max(110.0, float(np.percentile(v[sat], 75))) if sat.sum() >= 8 else 110.0
    lit = sat & (v > thr)
    n = {"red": int((lit & ((h < 10) | (h > 155))).sum()), "amber": int((lit & (h >= 12) & (h <= 24)).sum()),
         "green": int((lit & (h >= 50) & (h <= 100)).sum())}
    best = max(n, key=n.get)
    return best if n[best] >= 3 else "dark"


def barrier_state(patch, ref_closed_share=None):
    """Barrier arms are red-and-white striped: share of red + white pixels where the CLOSED arm would lie."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (s > 80) & (v > 80) & ((h < 10) | (h > 170))
    white = (s < 40) & (v > 190)
    return float((red | white).mean())


def shift_to_ref(frame, ref, scale=0.25):
    """(dx, dy) to add to reference-frame pixels to land on the same scene point in this frame
    (global translation by phase correlation on a downscaled image; enough for shake and small re-framing)."""
    a = cv2.resize(ref, None, fx=scale, fy=scale).astype(np.float32)
    b = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale).astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(a, b, win)
    return (sx / scale, sy / scale) if resp > 0.05 else (0.0, 0.0)


def load_rois(cam, source):
    """(rois, reference-frame path). source 'auto' = detector boxes (rv34, signal_dets/<cam>.json),
    'manual' = hand marks (signal_rois.json)."""
    here = Path(__file__).parent
    if source == "auto":
        p = here / "signal_dets" / f"{cam}.json"
        if not p.exists():
            return [], None
        d = json.load(open(p))
        # "use": false = removed in the one-time human check (head faces away / sideways)
        rois = [{"kind": "traffic_light", "name": h["name"], "lamp_box": h["box"]} for h in d["heads"]
                if h.get("use", True)]
        return rois, p.with_name(d["ref"])
    p = here / "signal_rois.json"
    if not p.exists():
        return [], None
    store = json.load(open(p))
    ref_name = store.get("_ref", {}).get(cam)
    return store.get(cam, []), (p.with_name(ref_name) if ref_name else None)


def state_timelines(video, cam, every_s=0.5, r=9, source="auto"):
    rois, ref_p = load_rois(cam, source)
    if not rois:
        return []
    ref = cv2.imread(str(ref_p), cv2.IMREAD_GRAYSCALE) if ref_p and ref_p.exists() else None
    series = {i: [] for i in range(len(rois))}
    for t, f in frames(video, every_s):
        dx, dy = shift_to_ref(f, ref) if ref is not None else (0, 0)
        for i, m in enumerate(rois):
            if "lamp_box" in m:                      # detector box around a whole signal head
                x1, y1, x2, y2 = (np.array(m["lamp_box"]) + [dx, dy, dx, dy]).astype(int)
                series[i].append((t, lamp_colour(f[max(0, y1):y2, max(0, x1):x2])))
            elif "box" in m:
                x1, y1, x2, y2 = (np.array(m["box"]) + [dx, dy, dx, dy]).astype(int)
                series[i].append((t, barrier_state(f[max(0, y1):y2, max(0, x1):x2])))
            else:
                x, y = int(m["x"] + dx), int(m["y"] + dy)
                series[i].append((t, lamp_colour(f[max(0, y - r):y + r, max(0, x - r):x + r])))
    out = []
    for i, m in enumerate(rois):
        s = series[i]
        if m["kind"] != "barrier" and all(v == "dark" for _, v in s):
            # never seen lit in this clip: faces away from the camera, or too small to read
            out.append({"kind": m["kind"], "name": m["name"], "readable": False, "timeline": []})
            continue
        if m["kind"] == "barrier":
            vals = np.array([v for _, v in s])
            thr = (vals.max() + vals.min()) / 2 if vals.max() - vals.min() > 0.15 else None
            st = [(t, ("down (closed)" if v >= thr else "up (open)") if thr else
                   ("down (closed)" if v > 0.35 else "up (open)")) for t, v in s]
        else:
            st = s
        # smooth: a state must hold for 2 samples (1 s) to count; then list the changes
        runs, cur, start = [], None, 0.0
        for k, (t, v) in enumerate(st):
            nxt = st[k + 1][1] if k + 1 < len(st) else v
            if v != cur and (v == nxt or k + 1 == len(st)):
                if cur is not None:
                    runs.append((start, t, cur))
                cur, start = v, t
        runs.append((start, st[-1][0] + every_s, cur))
        out.append({"kind": m["kind"], "name": m["name"],
                    "timeline": [{"from": round(a, 1), "to": round(b, 1), "state": v} for a, b, v in runs]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(paths.PACK))
    ap.add_argument("--clip", required=True)
    ap.add_argument("--signals", choices=["auto", "manual"], default="auto",
                    help="auto = detector boxes from the server (signal_dets/), manual = hand marks (signal_rois.json)")
    ap.add_argument("--out", default=str(paths.OUT / "replab"))
    args = ap.parse_args()
    video = Path(args.pack) / "videos" / f"{args.clip}.mp4"
    out = Path(args.out) / args.clip
    out.mkdir(parents=True, exist_ok=True)
    res = {"sky": sky_facts(video), "lamp_candidates": lamp_candidates(video, out / "lamp_candidates.jpg"),
           "states": [x for x in state_timelines(video, args.clip.split("__")[0], source=args.signals)
                      if x.get("readable", True)]}
    for s in res["states"]:
        print(f"  {s['kind']} '{s['name']}': " + ", ".join(f"{x['state']} {x['from']:g}-{x['to']:g}s" for x in s["timeline"]))
    json.dump(res, open(out / "scene_state.json", "w"), indent=1)
    print(args.clip, json.dumps(res["sky"]), "| lamp candidates:",
          [(d["colour"], d["x"] + d["w"] // 2, d["y"] + d["h"] // 2, d["lit_share"]) for d in res["lamp_candidates"]])


if __name__ == "__main__":
    main()
