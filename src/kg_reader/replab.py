"""
replab -- local representation lab (2026-11-13). Builds several representations of ONE clip from the same
detector tracks so they can be compared side by side. CPU only; needs the video only for colours.

  R1  current graph (v3 STSG, from graphs_det): every node attribute and edge as a triple
  R2  layered (Anwar idea 1): STATIC (camera/scene) | SPATIAL (snapshots: where everyone is, who is in front of whom)
      | TEMPORAL (per object: path through zones, direction, stops; events in order)
  R3  frame-difference (Anwar idea 2): snapshots every STEP s, then only WHAT CHANGED between consecutive
      snapshots (moved zone, moved toward/away/left/right, appeared, disappeared, overtook)
  +   object attributes for R2/R3: type (detector class) and colour (from video crops, HSV vote)

  python replab.py --clip Set_11__clip_000            # data from $KG_DATA (see paths.py)
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import paths

STEP = 1.0            # snapshot spacing (s) for R2 spatial / R3
MOVE_MIN = 0.03       # normalised displacement between snapshots that counts as movement
STILL_RANGE_H = 0.4   # parked: position range < this x median box height over the whole track (as v3)
IN_FRONT_DY = 0.02    # same lane, bottom edge lower by this much = closer to the camera
COLOUR_MIN_PX = 40    # give a colour only from frames where the box is at least this many pixels wide AND high
FIXTURE_MAX_PX = 25   # a parked object smaller than this (box height, px) may be a sign / pole, not a vehicle

# Bird's-eye road map per camera: 4 image points (px, 1920x1080) of a road rectangle -> road coordinates (m).
# x across the road, y along the road away from the camera. Real width from lane count (3.5 m/lane); the length
# is an estimate, so speeds are approximate; directions, lanes and turns are affected much less.
BEV = {
    "Set_11": {"img": [(785, 1080), (1100, 1080), (1040, 730), (920, 730)],
               "road": [(0.0, 0.0), (10.5, 0.0), (10.5, 45.0), (0.0, 45.0)],
               "carriageways": [("near-side carriageway (traffic toward the camera)", -2.0, 11.5),
                                ("far-side carriageway (traffic away from the camera)", 11.5, 40.0)],
               "lane_w": 3.5},
}


# ── loading ────────────────────────────────────────────────────────────────

def load(pack, clip):
    pack = Path(pack)
    rec = json.load(open(pack / "perception_det" / f"{clip}.json"))
    cam = json.load(open(pack / "camera" / f"{clip.split('__')[0]}.json"))
    qs = [json.loads(l) for l in open(pack / "questions_dev.jsonl", encoding="utf-8") if l.strip()]
    qs = [q for q in qs if f"{q['set']}__{Path(q['video_file_path']).stem}" == clip]
    graph = json.load(open(pack / "graphs_det" / f"{clip}.json"))
    return rec, cam["geometry"], qs, graph, pack / "videos" / f"{clip}.mp4"


def band(v, bands):
    for name, lo, hi in bands:
        if lo <= v < hi:
            return name
    return bands[-1][0] if v >= bands[-1][2] else bands[0][0]


def tracks_of(rec):
    out = {}
    for tid, tr in rec["tracks"].items():
        a = np.asarray(sorted(tr["obs"]), dtype=float)            # t, x1, y1, x2, y2, conf
        out[tid] = {"type": tr.get("det_cls") or tr["cls"], "cls": tr["cls"], "t": a[:, 0],
                    "cx": (a[:, 1] + a[:, 3]) / 2, "by": a[:, 4], "h": a[:, 4] - a[:, 2], "box": a[:, 1:5]}
    return out


# ── attributes: colour from video crops ───────────────────────────────────

def pixel_colour(h, s, v):
    if v < 50:
        return "black"
    if s < 45:
        return "white" if v > 175 else ("silver" if v > 120 else "grey")
    if h < 10 or h >= 170:
        return "red" if v > 110 else "maroon"
    if h < 22:
        return "orange" if v > 140 else "brown"
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    return "purple"


def colours(video, T, rec, n_samples=5):
    """Colour per track: centre 50% of the box on up to n_samples frames, per-pixel HSV names, majority vote.
    Returns {tid: (colour, share)} and the crops (for a visual check)."""
    cap = cv2.VideoCapture(str(video))
    fps, W, H = cap.get(cv2.CAP_PROP_FPS) or 25.0, rec["width"], rec["height"]
    out, crops = {}, {}
    for tid, tr in T.items():
        px_w = (tr["box"][:, 2] - tr["box"][:, 0]) * W
        px_h = (tr["box"][:, 3] - tr["box"][:, 1]) * H
        tr["px_h"] = float(np.median(px_h))
        big = np.where((px_w >= COLOUR_MIN_PX) & (px_h >= COLOUR_MIN_PX))[0]
        if len(big) == 0:
            out[tid] = ("", 0.0)                      # too small to tell: say nothing about colour
            continue
        idx = big[np.linspace(0, len(big) - 1, min(n_samples, len(big))).astype(int)]
        votes, crop_keep = Counter(), None
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tr["t"][i] * fps)))
            ok, fr = cap.read()
            if not ok:
                continue
            x1, y1, x2, y2 = tr["box"][i] * [W, H, W, H]
            w, h = x2 - x1, y2 - y1
            c = fr[int(y1 + .25 * h):int(y2 - .25 * h), int(x1 + .25 * w):int(x2 - .25 * w)]
            if c.size == 0:
                continue
            crop_keep = fr[int(max(0, y1)):int(y2), int(max(0, x1)):int(x2)]
            # gray-world white balance from the whole frame removes camera colour casts (Set_14 is blue-tinted)
            gain = fr.reshape(-1, 3).mean(0)
            c = np.clip(c.astype(np.float32) * (gain.mean() / np.maximum(gain, 1)), 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            votes.update(pixel_colour(*p) for p in hsv[:: max(1, len(hsv) // 400)])
        if votes:
            tot = sum(votes.values())
            dark = votes.pop("black", 0)
            # windscreens and shadows are dark on every car: black only if the crop is mostly dark
            if dark / tot >= 0.6 or not votes:
                col, share = "black", dark / tot
            else:
                col, n = votes.most_common(1)[0]
                share = n / (tot - dark)
            out[tid] = (col, round(share, 2)) if share >= 0.45 else ("", round(share, 2))   # no clear winner: no colour
            crops[tid] = crop_keep
    cap.release()
    return out, crops


# ── bird's-eye road map ───────────────────────────────────────────────────

def bev_for(cam, W, H):
    cfg = BEV.get(cam)
    if not cfg:
        return None
    M = cv2.getPerspectiveTransform(np.float32(cfg["img"]), np.float32(cfg["road"]))
    return {**cfg, "M": M, "W": W, "H": H}


def to_road(bev, cx, by):
    pts = np.float32(np.stack([cx * bev["W"], by * bev["H"]], 1)).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, bev["M"]).reshape(-1, 2)


def lane_of(bev, x):
    lo = next((lo for _, lo, hi in bev["carriageways"] if lo <= x < hi), 0.0)
    return int(np.clip(np.floor((x - max(lo, 0.0)) / bev["lane_w"]), 0, 3)) + 1


def road_facts(bev, tr):
    """Real-road description of one track: carriageway, lane, heading, turn, lane change, approx speed."""
    xy = to_road(bev, tr["cx"], tr["by"])
    ok = (xy[:, 1] > -5) & (xy[:, 1] < 60)                # beyond the mapped stretch, pixel jitter becomes metres
    if ok.sum() < 3:
        return None
    xy, t = xy[ok], tr["t"][ok]
    q = max(1, len(xy) // 4)
    x0, x1 = float(np.median(xy[:q, 0])), float(np.median(xy[-q:, 0]))
    cw = next((n for n, lo, hi in bev["carriageways"] if lo <= x0 < hi), "off the mapped road")
    d = xy[-1] - xy[0]
    dist = float(np.hypot(*d))
    f = {"carriageway": cw, "lane_start": lane_of(bev, x0), "lane_end": lane_of(bev, x1),
         "dist_m": round(dist, 1), "speed_kmh": round(3.6 * dist / max(t[-1] - t[0], 0.2))}
    if dist < 2.0:
        f["heading"] = "stationary"
        return f
    along, across = d[1], d[0]
    if abs(along) >= abs(across):
        f["heading"] = "drives away from the camera along the road" if along > 0 else \
            "drives toward the camera along the road"
    else:
        f["heading"] = "crosses the road to the right" if across > 0 else "crosses the road to the left"
    n = len(xy)
    if n >= 6:
        a, b = xy[n // 3] - xy[0], xy[-1] - xy[2 * n // 3]
        if np.hypot(*a) > 1 and np.hypot(*b) > 1:
            ang = np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))
            if abs(ang) > 150:
                f["turn"] = "makes a U-turn"
            elif abs(ang) > 45:
                f["turn"] = "turns " + ("left" if ang > 0 else "right")
    near = float(np.median(xy[:, 1])) < 30.0                 # lane changes only where lanes are resolvable
    if near and f["lane_end"] != f["lane_start"] and abs(x1 - x0) > 2.5:
        f["lane_change"] = f"lane {f['lane_start']} -> lane {f['lane_end']}"
    return f


# ── shared per-track facts ────────────────────────────────────────────────

def track_facts(T, geo, dur, bev=None):
    F = {}
    for tid, tr in T.items():
        t, cx, by, h = tr["t"], tr["cx"], tr["by"], tr["h"]
        hm = max(float(np.median(h)), 1e-3)
        parked = max(np.ptp(cx), np.ptp(by)) < STILL_RANGE_H * hm
        depth = [band(y, geo["depth"]) for y in by]
        lane = [band(x, geo["lateral"]) for x in cx]
        path = [depth[0]] + [d for p, d in zip(depth, depth[1:]) if d != p]
        dy, dx = by[-1] - by[0], cx[-1] - cx[0]
        if parked:
            move = "does not move"
        else:
            parts = []
            if abs(dy) >= 0.10:
                parts.append("toward the camera" if dy > 0 else "away from the camera")
            if abs(dx) >= 0.10:
                parts.append("to the right" if dx > 0 else "to the left")
            move = "moves " + " and ".join(parts) if parts else "moves a little"
        F[tid] = {"first": round(float(t[0]), 1), "last": round(float(t[-1]), 1), "parked": parked,
                  "path": path, "lanes": sorted(set(lane), key=lane.index), "move": move,
                  "enters": {d: round(float(t[i]), 1) for i, d in enumerate(depth) if i and depth[i - 1] != d
                             and d not in depth[:i]},
                  "leaves_view": float(t[-1]) < dur - 0.5,
                  # box size cannot tell a distant car from a pole (tested on Set_11_000): no fixture guess here
                  "maybe_fixture": False,
                  "road": road_facts(bev, tr) if bev else None}
    return F


def name(tid, T, col):
    c = col.get(tid, ("", 0))[0]
    return f"{c + ' ' if c else ''}{T[tid]['type']} #{tid}"


def snapshot(T, geo, t):
    """Objects visible at time t (nearest sample within 0.25 s): zone, lane, bottom y."""
    snap = {}
    for tid, tr in T.items():
        i = int(np.argmin(np.abs(tr["t"] - t)))
        if abs(tr["t"][i] - t) <= 0.25:
            snap[tid] = {"zone": band(tr["by"][i], geo["depth"]), "lane": band(tr["cx"][i], geo["lateral"]),
                         "by": float(tr["by"][i]), "cx": float(tr["cx"][i])}
    return snap


def snap(S, t):
    """Stored snapshot at time t (kg.json AT relations; times are multiples of STEP)."""
    return S["snaps"].get(round(float(t), 3), {})


def where(v):
    """'in midground, centre lane' for road objects; 'in the sky, right side' for planes (no lanes in the sky)."""
    return f"in the sky, {v['lane']} side" if v["zone"] == "sky" else f"in {v['zone']}, {v['lane']} lane"


def in_front_pairs(snap):
    """(a, b): a is closer to the camera than b in the same lane (road objects only, not the sky)."""
    return {(a, b) for a in snap for b in snap if a != b and snap[a]["lane"] == snap[b]["lane"]
            and "sky" not in (snap[a]["zone"], snap[b]["zone"]) and snap[a]["by"] - snap[b]["by"] > IN_FRONT_DY}


# ── sky objects (airplanes; server rv38) ─────────────────────────────────

SKY_DIR = paths.SKY
SKY_SOURCES = ("sky_objects", "sky_objects_tiles")      # full frame + tracker; sky tiles at zoom (recall test)
SKY_JOIN_GAP = 2.0       # pieces of one plane: <= 2 s apart and close in the image (Set_28_001: 4 pieces, 1 plane)
SKY_MIN_MOVE = 0.03      # tile run: a plane moves sideways (|dx| >= 0.03 of width); still boxes (lamp heads, roof
                         # edges, jittering up/down) are dropped. Dev: real planes 0.046-0.24, false <= 0.013 (2026-11-24)


def sky_planes(clip, sky_dir=SKY_DIR):
    """Airplanes of the clip: detections of all available rv38 runs, pieces joined. POSITIVE facts only: the
    detector finds about half of the planes (dev, 2026-11-23), so 'no plane detected' is never stated."""
    pieces = []
    for src in SKY_SOURCES:
        p = Path(sky_dir) / src / f"{clip}.json"
        if p.exists():
            for o in json.load(open(p))["objects"]:
                if src == "sky_objects_tiles" and abs(o["dx"]) < SKY_MIN_MOVE:
                    continue                                 # still box: a lamp head / roof edge, not a plane
                b = o["median_box"]
                pieces.append({"first": o["first"], "last": o["last"], "cx": (b[0] + b[2]) / 2,
                               "cy": (b[1] + b[3]) / 2, "dx": o["dx"], "src": src})
    planes = []
    for pc in sorted(pieces, key=lambda x: x["first"]):
        pl = next((q for q in planes if pc["first"] - q["last"] <= SKY_JOIN_GAP
                   and np.hypot(pc["cx"] - q["cx"], pc["cy"] - q["cy"]) < 0.15), None)
        if pl is None:
            planes.append(dict(pc, n=1, srcs={pc["src"]}))
        else:
            w = pl["n"]                                       # back-to-back pieces: movements add up;
            dx = pl["dx"] + pc["dx"] if pc["first"] >= pl["last"] else max(pl["dx"], pc["dx"], key=abs)  # overlap: no
            pl.update(last=max(pl["last"], pc["last"]), cx=(pl["cx"] * w + pc["cx"]) / (w + 1),
                      cy=(pl["cy"] * w + pc["cy"]) / (w + 1), dx=dx, n=w + 1)
            pl["srcs"].add(pc["src"])
    return planes


def add_sky(T, F, snaps, planes, dur):
    """Planes as objects in zone 'sky' (ids A1, A2, ...): facts, and positions in the stored snapshots."""
    for i, pl in enumerate(planes, 1):
        k = f"A{i}"
        side = "left" if pl["cx"] < 1 / 3 else ("centre" if pl["cx"] < 2 / 3 else "right")
        T[k] = {"type": "airplane"}
        F[k] = {"first": round(pl["first"], 1), "last": round(pl["last"], 1), "parked": False, "path": ["sky"],
                "lanes": [side], "move": ("flies across the sky to the " + ("right" if pl["dx"] > 0 else "left"))
                if abs(pl["dx"]) >= 0.10 else f"is in the sky on the {side} side of the view",
                "enters": {}, "leaves_view": pl["last"] < dur - 0.5, "maybe_fixture": False, "road": None,
                "detected_by": sorted(pl["srcs"])}
        for t in snaps:
            if pl["first"] - 0.25 <= t <= pl["last"] + 0.25:
                snaps[t][k] = {"zone": "sky", "lane": side, "by": float(pl["cy"]), "cx": float(pl["cx"])}


# ── static layer (per location, static_layer.json) ────────────────────────

SKY_DAY, SKY_EVENING, SKY_NIGHT = 170, 110, 60    # sky brightness (V, 0-255) bands
STATIC_MODE = "manual"     # "manual" = hand-written static_layer.json, "auto" = static_auto_build (no human)


def static_lines(cam):
    if STATIC_MODE == "auto":
        from static_auto_build import auto_static
        group, facts = auto_static(cam)
        if not facts:
            return []
        head = (f"location shared by cameras {', '.join(group)} (matched automatically)" if len(group) > 1
                else f"camera {cam}")
        return [f"{head}; static facts drafted automatically (detector + scene description)"] + facts
    p = Path(__file__).with_name("static_layer.json")
    if not p.exists():
        return []
    for loc, L in json.load(open(p, encoding="utf-8"))["locations"].items():
        if cam in L["cameras"]:
            out = [f"location {loc}: {L['setting']}; this camera: {L['cameras'][cam]}"]
            out += [f"{f['entity']}: {f['value']}" + (" (to be confirmed)" if f["confidence"] == "check" else "")
                    for f in L["facts"]]
            return out
    return []


# ── R1: current graph ─────────────────────────────────────────────────────

def r1(graph):
    lines = []
    for n in graph["nodes"]:
        for rel, val in n.get("attrs", []):
            lines.append(f"({n['id']}, {rel}, {val})")
    for e in graph["edges"]:
        t = f", t={e['t']:g}" + (f"-{e['t_end']:g}" if e.get("t_end") is not None else "") if "t" in e else ""
        lines.append(f"({e['source']}, {e['key']}, {e['target']}{t})")
    return lines


# ── R2: layered ───────────────────────────────────────────────────────────

def light_level(sky, px):
    """daylight / evening / dusk / night. From the SKY brightness when known (fair test 2026-11-16: daytime skies
    186-210, every Set_28 evening clip <= 151; the old whole-frame rule called dusk 'daylight'); else the old rule."""
    v = sky.get("sky_brightness") if sky else None
    if v is None:
        return "daylight" if px.get("mean_brightness", 0) > 80 else "dark / night"
    if v >= SKY_DAY:
        return "daylight"
    if v >= SKY_EVENING:
        return "evening, low sun"
    if v >= SKY_NIGHT:
        return "dusk, getting dark"
    return "night"


def time_of_day(level):
    """Plain wording of light_level (2026-11-18: 'evening, low sun (not full daylight)' made Qwen answer 'unknown'
    to 'is it daytime?'). Say the yes/no answer explicitly."""
    return ("time of day: daytime (full daylight)" if level == "daylight"
            else f"time of day: {level} (it is not daytime)")


def light_rule_lines(states):
    """Which traffic the visible lights control. A head is only read (has a timeline) when its lamps are lit TOWARD
    the camera, so it faces the camera and controls traffic moving AWAY from the camera (toward the light).
    2026-11-17: without this, models read 'car #3 (coming toward the camera) jumped the red light'."""
    names = [s["name"] for s in states if s.get("kind") == "traffic_light" and s.get("timeline")]
    if not names:
        return []
    return [f"traffic lights {', '.join(repr(n) for n in names)}: face the camera, so they control traffic moving "
            "AWAY from the camera (toward the lights); the lights for traffic coming TOWARD the camera face away "
            "and are not visible, so their state is unknown"]


def r2_static(rec, dur, sky=None, states=()):
    """STATIC block of the clip (stored verbatim in kg.json as ordered fact nodes)."""
    px = rec.get("pixel", {})
    loc = static_lines(rec.get("set", ""))
    lighting = f"{time_of_day(light_level(sky, px))}; clip {dur:g} s"
    zones = ("image zones used below: background (far) -> midground -> foreground (just below the camera); "
             "image lanes: left / centre / right")
    if loc:      # hand-written location facts replace the generic automatic guesses (which contradicted them)
        static = [lighting] + loc + [zones]
    else:
        static = [f"camera: fixed, elevated, looking along the road; clip {dur:g} s", lighting,
                  f"road marking: {px.get('road_marking', 'none detected')}",
                  f"building facade colour: {px.get('facade_colour', '?')}",
                  f"vegetation: {'present' if px.get('vegetation_fraction', 0) > 0.03 else 'little or none'}", zones]
    static += light_rule_lines(states)
    return static


def r2_layers(S):
    """SPATIAL and TEMPORAL layers of R2, from the stored KG view S (kg.view)."""
    T, F, col, dur = S["T"], S["F"], S["col"], S["dur"]
    spatial = []
    for t in np.arange(0, dur, STEP * 2):                    # every 2 s keeps R2 readable
        s = snap(S, t)
        if not s:
            continue
        who = "; ".join(f"{name(k, T, col)} {where(v)}" for k, v in sorted(s.items()))
        fr = ", ".join(f"{name(a, T, col)} in front of {name(b, T, col)}" for a, b in sorted(in_front_pairs(s)))
        spatial.append(f"t={t:g}s: {who}" + (f" | {fr}" if fr else ""))
    temporal = []
    for tid in sorted(F, key=lambda k: F[k]["first"]):
        f = F[tid]
        path = " -> ".join(f["path"])
        rd = f["road"]
        # road facts only for visible image motion: far away, pixel jitter becomes metres (Set_11_002 #1, #2)
        if rd and not f["parked"] and rd["heading"] != "stationary" and f["move"] not in ("moves a little",):
            mv = (f"{rd['heading']} on the {rd['carriageway']}, lane {rd['lane_start']}"
                  + (f"; {rd['turn']}" if rd.get("turn") else "")
                  + (f"; changes {rd['lane_change']}" if rd.get("lane_change") else "")
                  + f"; about {rd['speed_kmh']} km/h")
        else:
            mv = f["move"]
        fx = "; small and never moves: possibly a sign or pole, not a vehicle" if f["maybe_fixture"] else ""
        temporal.append(f"{name(tid, T, col)}: seen {f['first']:g}-{f['last']:g}s; {mv}; zones {path}"
                        + ("; leaves the view" if f["leaves_view"] else "") + fx)
    ev = sorted((t, f"{name(k, T, col)} enters the {z}") for k in F for z, t in F[k]["enters"].items())
    if ev:
        temporal.append("order of events: " + "; ".join(f"{t:g}s {e}" for t, e in ev))
    return {"spatial": spatial, "temporal": temporal}


def r2_text(S):
    L = r2_layers(S)
    ctx = [f"{x['kind'].replace('_', ' ')} '{x['name']}': " + ", ".join(
        f"{r['state']} {r['from']:g}-{r['to']:g}s" for r in x["timeline"]) for x in S["states"]]
    return (["[STATIC]"] + S["static"] + ["[SPATIAL snapshots]"] + L["spatial"]
            + ["[TEMPORAL]"] + L["temporal"] + (["[CONTEXT: state of fixed objects]"] + ctx if ctx else []))


def r3_text(S):
    T, F, col = S["T"], S["F"], S["col"]
    objs = []
    for k in sorted(F, key=lambda k: F[k]["first"]):
        rd = F[k].get("road")
        objs.append(name(k, T, col) + (" (parked)" if F[k]["parked"] else "")
                    + (" (possibly a sign/pole)" if F[k]["maybe_fixture"] else "")
                    + (f" on the {rd['carriageway']}" if rd and not F[k]["parked"]
                       and F[k]["move"] != "moves a little" else ""))
    # 2026-11-18: R3 carries its own static block (it used to say "see R2", so R3 alone had no static facts)
    return ["[STATIC]"] + S["static"] + ["[OBJECTS] " + "; ".join(objs)] + r3(S)


# ── R3: frame difference ──────────────────────────────────────────────────

def r3(S):
    T, col, dur, F, bev, states = S["T"], S["col"], S["dur"], S["F"], S["bev"], S["states"]
    lines, prev, prev_front = [], {}, set()
    for t in np.arange(0, dur + 1e-6, STEP):
        s = snap(S, t)
        front = in_front_pairs(s)
        ch = []
        if t == 0:
            ch.append("start: " + "; ".join(f"{name(k, T, col)} {where(v)}"
                                            for k, v in sorted(s.items())))
        else:
            for k in sorted(s.keys() - prev.keys()):
                ch.append(f"{name(k, T, col)} appears in {s[k]['zone']}")
            for k in sorted(prev.keys() - s.keys()):
                ch.append(f"{name(k, T, col)} disappears (last in {prev[k]['zone']})")
            for k in sorted(s.keys() & prev.keys()):
                a, b = prev[k], s[k]
                d = []
                if b["zone"] != a["zone"]:
                    d.append(f"{a['zone']} -> {b['zone']}")
                dy, dx = b["by"] - a["by"], b["cx"] - a["cx"]
                if bev is None and b["lane"] != a["lane"]:   # image bands: perspective artefacts if a map exists
                    d.append(f"lane {a['lane']} -> {b['lane']}")
                if abs(dy) >= MOVE_MIN:
                    d.append("toward camera" if dy > 0 else "away from camera")
                if bev is None and abs(dx) >= MOVE_MIN:
                    d.append("right" if dx > 0 else "left")
                if d:
                    ch.append(f"{name(k, T, col)} moves: " + ", ".join(d))
            for a, b in sorted(front - prev_front):
                if (b, a) in prev_front:
                    ch.append(f"{name(a, T, col)} overtakes / passes {name(b, T, col)}")
        if bev is not None and F and t > 0:          # road-map events (turn, lane change) in the interval the track ends
            for k in sorted(prev.keys()):
                rd = F[k].get("road") or {}
                if t - STEP < F[k]["last"] <= t + 1e-6 or (t + STEP > dur and F[k]["last"] > t - STEP):
                    for ev in (rd.get("turn"), rd.get("lane_change") and "changes " + rd["lane_change"]):
                        if ev:
                            ch.append(f"{name(k, T, col)} {ev}")
        for stt in states:                            # context layer: fixed objects whose state changes
            for k, run in enumerate(stt["timeline"]):
                if t == 0 and k == 0:
                    ch.append(f"{stt['kind'].replace('_', ' ')} '{stt['name']}' is {run['state']}")
                elif k > 0 and t - STEP < run["from"] <= t + 1e-6:
                    ch.append(f"{stt['kind'].replace('_', ' ')} '{stt['name']}' turns {run['state']} at {run['from']:g}s")
        if ch:
            lines.append(f"{max(0, t - STEP):g}-{t:g}s: " + " | ".join(ch) if t else "0s: " + " | ".join(ch))
        elif t:
            lines.append(f"{t - STEP:g}-{t:g}s: no change")
        prev, prev_front = s, front
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(paths.PACK))
    ap.add_argument("--clip", default="Set_11__clip_000")
    ap.add_argument("--out", default=str(paths.OUT / "replab"))
    ap.add_argument("--static", choices=["manual", "auto"], default="auto",
                    help="auto = fully automatic static layer (default: reproducible); manual = hand-written")
    args = ap.parse_args()
    global STATIC_MODE
    STATIC_MODE = args.static
    rec, geo, qs, graph, video = load(args.pack, args.clip)
    dur = float(rec.get("duration", 10.0))
    T = tracks_of(rec)
    col, crops = colours(video, T, rec)
    col = {k: v for k, v in col.items() if v[0]}
    out = Path(args.out) / args.clip
    out.mkdir(parents=True, exist_ok=True)

    ss_p = out / "scene_state.json"
    ss = json.load(open(ss_p)) if ss_p.exists() else {}
    # colours only in daylight: at dusk the camera turns dark cars brown / red / blue (4 false facts in the fair test)
    if light_level(ss.get("sky", {}), rec.get("pixel", {})) != "daylight":
        col = {}
    # 2026-11-23: R2-R10 are rendered from the single stored KG (kg.py -> kg.json); this script keeps R1 (the OLD
    # graph, the baseline) and the human check sheets
    reps = {"R1_current_graph": r1(graph)}
    for k, lines in reps.items():
        (out / f"{k}.txt").write_text("\n".join(lines), encoding="utf-8")
    # colour check sheet: one crop per track with its label
    tiles = []
    for tid, c in crops.items():
        if c is None or c.size == 0:
            continue
        tile = cv2.resize(c, (160, 120))
        cv2.putText(tile, f"#{tid} {col.get(tid, ('?', ''))[0]} {col.get(tid, ('', ''))[1]}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1)
        tiles.append(tile)
    if tiles:
        rows = [np.hstack(tiles[i:i + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[i:i + 4])))
                for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(out / "colour_check.jpg"), np.vstack(rows))
    (out / "questions.txt").write_text("\n".join(f"[{q['qtype']}] {q['question']}  ->  {q['actual_answer']}"
                                                 for q in qs), encoding="utf-8")
    print(f"clip {args.clip}: {len(T)} tracks; colours {dict((k, v[0]) for k, v in col.items())}")
    for k, lines in reps.items():
        print(f"\n===== {k}: {len(lines)} lines, {sum(len(l) for l in lines)} chars")
        print("\n".join(lines[:40]) + ("\n..." if len(lines) > 40 else ""))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
