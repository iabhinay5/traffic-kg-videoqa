"""
Perception record -> Spatio-Temporal Scene Graph (STSG).

G is a networkx.MultiDiGraph. Every node has:
  ntype  one of config.ALL_NODE_TYPES
  label  short natural-language description (used by the embedding linker)
  attrs  list of [relation, value] literal facts about the node
Every edge has key = relation name. Event and TimeAnchor nodes carry `t`
(seconds from clip start); Event nodes may also carry `t_end`.

Node types and relations
  Clip            clip
  StaticEntity    facade, road_marking, vegetation              clip -has_part-> *
                  facade -located_on_side-> zone ; road_marking -painted_on-> marked_area
  Layout          marked_area                                   marked_area -part_of-> zone:centre
  Knowledge       kb:*  (knowledge.py; MUTCD-derived)           road_marking -instance_of-> kb:*
  SceneCondition  scene:illumination                            clip -has_condition-> *
  Zone            zone:{background,midground,foreground,left,centre,right}
                  zone:a -nearer_to_camera_than-> zone:b
  Track           track:{id}  (pixel-motion agent, or s{n} = stationary agent from calibrate.py)
  Event           ev:{n}  kinds: appears / enters / approaches_camera / moves_away / stops / exits_view
                  track -performs-> ev ; ev -in_zone-> zone ; ev -in_lane-> zone
  (agent-agent)   track -closer_to_camera_same_lane-> track, track -near-> track,
                  track -arrives_before-> track   (edges carry t, t_end)
  (agent-layout)  track -passes_over-> marked_area, track -stops_on-> marked_area   (t, t_end)
  TimeAnchor      t:start, t:halfway, t:last_window, t:end
  (temporal)      x -before-> y  along the chronological chain of events + anchors
                  ev -simultaneous_with-> ev  (same sample time)
  Aggregate       agg:count:{cls}, agg:max_in:{zone}            clip -has_aggregate-> * ; agg -about-> zone
"""

from collections import defaultdict
import json

import networkx as nx
import numpy as np

from . import config as C
from .knowledge import attach_marking_knowledge

# Scene-condition thresholds (pixel statistics; frozen with the rest of config)
# dev: daylight cameras Set_11/Set_14 mean V 155-176; dusk/night Set_28 93-125 (annotated "evening",
# "night", "only sunset"). The first value (60) called every dusk clip daylight.
DAYLIGHT_MIN_BRIGHTNESS = 140.0
GLARE_LEVELS = [(0.02, "low"), (0.08, "moderate"), (1.01, "high")]

VEGETATION_PRESENT = 0.05

# Painted area analysed by the road-marking classifier (kg_features.classify_road_marking ROI)
MARKED_AREA = (0.30, 0.55, 0.70, 0.85)   # x1, y1, x2, y2 normalised

# Agent-agent relation thresholds
AHEAD_MARGIN = 0.03        # bottom-y lead (normalised) for closer_to_camera_same_lane
NEAR_DIST = 0.12           # normalised centroid distance for "near"
MIN_RELATION_S = 0.6       # a pairwise relation must hold this long


def _band(value, bands):
    for name, lo, hi in bands:
        if lo <= value < hi:
            return name
    return bands[-1][0]


def _add(G, nid, ntype, label, **kw):
    attrs = kw.pop("attrs", [])
    G.add_node(nid, ntype=ntype, label=label, attrs=attrs, **kw)


def _track_points(obs):
    a = np.asarray(obs, dtype=float)       # t, x1, y1, x2, y2, conf
    t = a[:, 0]
    cx = (a[:, 1] + a[:, 3]) / 2
    by = a[:, 4]                            # bottom edge = ground contact
    h = a[:, 4] - a[:, 2]
    return t, cx, by, h


def _zone_entries(t, zones_seq, persist):
    """Times at which the track enters each zone, requiring `persist`
    consecutive samples (fewer allowed if the track ends first)."""
    entries = []
    i, n = 0, len(zones_seq)
    prev = None
    while i < n:
        z = zones_seq[i]
        j = i
        while j < n and zones_seq[j] == z:
            j += 1
        run = j - i
        if z != prev and (run >= persist or j == n):
            entries.append((z, float(t[i]), i == 0))
            prev = z
        i = j
    return entries


def _slow_v3(t, cx, by, h):
    """v3: slow[i] for the step i -> i+1, from the speed over a ~STOP_WINDOW_S window centred on
    sample i, in box heights per second (perspective-fair, and robust to per-frame box jitter)."""
    n, w = len(t), C.STOP_WINDOW_S / 2
    slow = np.zeros(n - 1, dtype=bool)
    for i in range(n - 1):
        a = int(np.searchsorted(t, t[i] - w))
        b = int(np.searchsorted(t, t[i] + w, side="right")) - 1
        if b <= a:
            a, b = i, i + 1
        span = max(t[b] - t[a], 1e-3)
        hm = max(float(np.median(h[a:b + 1])), 1e-3)
        slow[i] = np.hypot(cx[b] - cx[a], by[b] - by[a]) / span / hm < C.STOP_SPEED_H
    return slow


def _stop_runs(t, cx, by, h=None):
    """h=None: v2 rule (frame-normalised per-step speed). h given: v3 rule (_slow_v3)."""
    runs = []
    if len(t) < 2:
        return runs
    if h is None:
        dt = np.diff(t)
        dt[dt <= 0] = 1e-3
        speed = np.hypot(np.diff(cx), np.diff(by)) / dt
        slow = speed < C.STOP_SPEED
    else:
        slow = _slow_v3(t, cx, by, h)
    i = 0
    while i < len(slow):
        if slow[i]:
            j = i
            while j < len(slow) and slow[j]:
                j += 1
            if t[j] - t[i] >= C.STOP_MIN_DURATION:
                runs.append((float(t[i]), float(t[j])))
            i = j
        else:
            i += 1
    return runs


def _runs(times, mask, min_len=MIN_RELATION_S):
    """(start, end) of maximal runs where mask holds for at least min_len seconds."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if times[j] - times[i] >= min_len:
                out.append((float(times[i]), float(times[j])))
            i = j + 1
        else:
            i += 1
    return out


def build_stsg(rec, last_window=C.LAST_WINDOW_DEFAULT, use_knowledge=True, calib=None, stationary=None,
               rules=None):
    """Build the STSG from a perception record (see perception.py).
    rules       "v2" (motion perception, frozen) or "v3" (detector perception: parked agents, box-relative
                stop speed, zone entry needs prior observation). Default: "v3" iff rec has "det_model".
    calib       per-camera geometry from calibrate.road_geometry (zones as fractions of the
                measured road); falls back to config.ZONES when None
    stationary  boxes from calibrate.stationary_agents: vehicles present for most of the clip,
                invisible to frame differencing; added as stationary agents
    use_knowledge=False drops the MUTCD layer (ablation)."""
    G = nx.MultiDiGraph()
    v3 = (rules or ("v3" if rec.get("det_model") else "v2")) == "v3"
    G.graph["rules"] = "v3" if v3 else "v2"
    dur = float(rec.get("duration") or 10.0)
    if calib:
        zcfg = {"depth": [tuple(b) for b in calib["depth"]], "lateral": [tuple(b) for b in calib["lateral"]]}
    else:
        zcfg = C.zones_for(rec.get("set", "default"))
    _add(G, "clip", "Clip", "the video clip", duration=dur,
         attrs=[["duration_seconds", round(dur, 1)]])

    # ── static entities + scene conditions (pixels) ─────────────────────────
    px = rec.get("pixel", {})
    if "facade_colour" in px:
        _add(G, "facade", "StaticEntity", "building facade colour appearance",
             attrs=[["has_colour", px["facade_colour"]],
                    ["colour_family", px["facade_colour_family"]],
                    ["glare_coverage", px.get("glare_coverage")]])
        G.add_edge("clip", "facade", key="has_part")
    if "road_marking" in px:
        _add(G, "road_marking", "StaticEntity", "painted road marking in the central lane",
             attrs=[["marking_type", px["road_marking"]]])
        G.add_edge("clip", "road_marking", key="has_part")
    if "vegetation_fraction" in px:
        _add(G, "vegetation", "StaticEntity", "trees, plants and greenery near the road",
             attrs=[["green_fraction_of_frame", px["vegetation_fraction"]],
                    ["green_fraction_road_centre", px["vegetation_centre_fraction"]],
                    ["present_near_road_centre", px["vegetation_centre_fraction"] >= VEGETATION_PRESENT]])
        G.add_edge("clip", "vegetation", key="has_part")
    if "mean_brightness" in px:
        day = px["mean_brightness"] >= DAYLIGHT_MIN_BRIGHTNESS
        glare = next(name for hi, name in GLARE_LEVELS if px["glare_fraction"] < hi)
        _add(G, "scene:illumination", "SceneCondition", "lighting, daytime or night, sun glare",
             attrs=[["time_of_day", "daylight" if day else "dark / night"],
                    ["mean_brightness_0_255", px["mean_brightness"]],
                    ["glare_level", glare]])
        G.add_edge("clip", "scene:illumination", key="has_condition")
        # No road-surface (wet/dry) node: the specular-reflection proxy (perception.road_specular_fraction,
        # still recorded) flagged dry roads as wet on the dev cameras, and dev has no wet examples to
        # calibrate it on, so an unvalidated wetness fact is left out.

    # ── zones ───────────────────────────────────────────────────────────────
    zlabel = {"background": "far background of the scene", "midground": "middle distance",
              "foreground": "immediate foreground, bottom of the frame, closest to the camera",
              "left": "left side of the frame", "centre": "central lane, middle of the frame",
              "right": "right side of the frame"}
    for name, _, _ in zcfg["depth"] + zcfg["lateral"]:
        _add(G, f"zone:{name}", "Zone", zlabel.get(name, name))
    order = C.DEPTH_ORDER
    for near, far in zip(order[::-1][:-1], order[::-1][1:]):
        G.add_edge(f"zone:{near}", f"zone:{far}", key="nearer_to_camera_than")

    # ── layout: where the static entities sit in the scene ──────────────────
    if "facade" in G:
        roi = C.SET_BUILDING_ROI.get(rec.get("set"), C.SET_BUILDING_ROI["default"])
        G.add_edge("facade", f"zone:{_band((roi[0] + roi[2]) / 2, zcfg['lateral'])}", key="located_on_side")
    if "road_marking" in G:
        _add(G, "marked_area", "Layout", "painted area of the central lane near the camera",
             region=list(MARKED_AREA))
        G.add_edge("road_marking", "marked_area", key="painted_on")
        G.add_edge("marked_area", "zone:centre", key="part_of")
        if use_knowledge:
            attach_marking_knowledge(G, _add)

    # ── time anchors ────────────────────────────────────────────────────────
    anchors = {"t:start": 0.0, "t:halfway": dur / 2,
               "t:last_window": max(0.0, dur - last_window), "t:end": dur}
    alabel = {"t:start": "start of the clip", "t:halfway": "halfway point of the clip",
              "t:last_window": f"start of the last {last_window:g} seconds",
              "t:end": "end of the clip"}
    for a, t in anchors.items():
        _add(G, a, "TimeAnchor", alabel[a], t=round(t, 2), attrs=[["time_s", round(t, 2)]])

    # ── tracks + events ─────────────────────────────────────────────────────
    events = []          # (t, node_id)
    ev_n = 0
    occupancy = defaultdict(lambda: defaultdict(set))   # time -> zone -> {track}
    class_tracks = defaultdict(set)
    tdata = {}           # track -> (t, cx, by, lane_seq)
    theight = {}         # track -> (box heights, parked)  [v3 stop rule]

    def add_event(kind, tid, t, label, depth=None, lane=None, t_end=None, **extra):
        nonlocal ev_n
        eid = f"ev:{ev_n}"
        ev_n += 1
        attrs = [["kind", kind], ["time_s", round(t, 1)]]
        if t_end is not None:
            attrs.append(["until_s", round(t_end, 1)])
        _add(G, eid, "Event", label, kind=kind, t=round(t, 2),
             t_end=None if t_end is None else round(t_end, 2), agent=tid, attrs=attrs, **extra)
        G.add_edge(tid, eid, key="performs")
        if depth:
            G.add_edge(eid, f"zone:{depth}", key="in_zone")
        if lane:
            G.add_edge(eid, f"zone:{lane}", key="in_lane")
        events.append((t, eid))
        return eid

    tracks = dict(rec.get("tracks", {}))
    if stationary:
        from .motion import classify_track
        ts = [round(float(x), 2) for x in np.arange(0.0, dur, 1.0)]
        for i, b in enumerate(stationary):
            obs = [[t] + list(b) for t in ts]
            tracks[f"s{i + 1}"] = {"cls": classify_track(obs, rec.get("width", 1920), rec.get("height", 1080)),
                                   "obs": obs, "stationary": True}

    for raw_id, tr in tracks.items():
        obs = sorted(tr["obs"])
        if len(obs) < C.MIN_TRACK_OBS:
            continue
        cls = tr["cls"]
        if cls not in C.AGENT_CLASSES:
            continue
        tid = f"track:{raw_id}"
        t, cx, by, h = _track_points(obs)
        depth_seq = [_band(y, zcfg["depth"]) for y in by]
        lane_seq = [_band(x, zcfg["lateral"]) for x in cx]
        still = bool(tr.get("stationary"))
        # v3: a track that never moves more than a fraction of its own box height is parked / standing.
        # It stays in the graph (and in counts and occupancy) but produces no motion events.
        parked = bool(v3 and not still and
                      max(np.ptp(cx), np.ptp(by)) < C.PARKED_MAX_MOVE_H * max(float(np.median(h)), 1e-3))
        word = "stationary " if still else ("parked " if parked else "")
        _add(G, tid, "Track", f"a {word}{cls}", cls=cls, stationary=still, **({"parked": parked} if v3 else {}),
             attrs=[["is_a", cls], ["first_seen_s", round(float(t[0]), 1)],
                    ["last_seen_s", round(float(t[-1]), 1)]] + ([["stationary", True]] if still else [])
             + ([["parked", True]] if parked else []))
        G.add_edge("clip", tid, key="contains_agent")
        class_tracks[cls].add(tid)
        tdata[tid] = (t, cx, by, lane_seq)
        theight[tid] = (h, parked)
        for ti, d, l in zip(t, depth_seq, lane_seq):
            k = round(float(ti), 2)
            occupancy[k][d].add(tid)
            occupancy[k][l].add(tid)
        if still:
            add_event("stops", tid, 0.0, f"{cls} is stationary for most of the clip",
                      depth=depth_seq[0], lane=lane_seq[0], t_end=dur)
            continue
        if parked:
            continue

        # "appears" = first seen in a zone (e.g. emerging from under the camera);
        # "enters" = arrives in a zone from another one. Only arrivals count as reaching a zone.
        # v3: an arrival also needs the track seen for ENTRY_PRIOR_S before it (else it is "appears").
        for z, te, at_start in _zone_entries(t, depth_seq, C.ZONE_PERSIST):
            at_start = at_start or (v3 and te - float(t[0]) < C.ENTRY_PRIOR_S)
            i = int(np.searchsorted(t, te))
            kind = "appears" if at_start else "enters"
            how = ("is already in" if te <= 0.3 else "appears in") if at_start else "enters"
            add_event(kind, tid, te, f"{cls} {how} the {z}", depth=z,
                      lane=lane_seq[min(i, len(lane_seq) - 1)], zone=z)

        # Moving down the frame is moving toward the camera for these elevated, road-facing
        # cameras. Box growth is not required: boxes are clipped at the frame's bottom edge.
        dy = by[-1] - by[0]
        if dy >= C.APPROACH_DY:
            add_event("approaches_camera", tid, float(t[0]), f"{cls} approaches the camera",
                      t_end=float(t[-1]))
        elif -dy >= C.APPROACH_DY:
            add_event("moves_away", tid, float(t[0]), f"{cls} moves away from the camera",
                      t_end=float(t[-1]))
        for s, e in _stop_runs(t, cx, by, h if v3 else None):
            i = int(np.searchsorted(t, s))
            add_event("stops", tid, s, f"{cls} is stopped", depth=depth_seq[i], lane=lane_seq[i],
                      t_end=e)
        if float(t[-1]) < dur - C.EXIT_MARGIN:
            add_event("exits_view", tid, float(t[-1]), f"{cls} leaves the view",
                      depth=depth_seq[-1], lane=lane_seq[-1])

    # order of arrival into each depth zone, per agent group
    for z in C.DEPTH_ORDER:
        ents = sorted((G.nodes[e]["t"], e) for _, e in events
                      if G.nodes[e]["kind"] == "enters" and G.nodes[e].get("zone") == z
                      and G.nodes[G.nodes[e]["agent"]]["cls"] in C.VEHICLE_CLASSES)
        for rank, (_, e) in enumerate(ents, 1):
            G.nodes[e]["vehicle_order"] = rank
            G.nodes[e]["attrs"].append([f"vehicle_arrival_order_in_{z}", rank])
        for (t1, e1), (_, e2) in zip(ents, ents[1:]):
            G.add_edge(G.nodes[e1]["agent"], G.nodes[e2]["agent"], key="arrives_before",
                       zone=z, t=t1, t_end=G.nodes[e2]["t"])

    # ── agent-layout relations: crossing / stopping on the painted area ─────
    if "marked_area" in G:
        x1, y1, x2, y2 = MARKED_AREA
        for tid, (t, cx, by, _) in tdata.items():
            inside = (cx >= x1) & (cx <= x2) & (by >= y1) & (by <= y2)
            if inside.any():
                ts = t[inside]
                G.add_edge(tid, "marked_area", key="passes_over", t=float(ts[0]), t_end=float(ts[-1]))
            h_t, parked_t = theight[tid]
            if parked_t:
                continue
            for s, e in _stop_runs(t, cx, by, h_t if v3 else None):
                i = int(np.searchsorted(t, s))
                if x1 <= cx[i] <= x2 and y1 <= by[i] <= y2:
                    G.add_edge(tid, "marked_area", key="stops_on", t=s, t_end=e)

    # ── agent-agent relations over shared time ──────────────────────────────
    ids = sorted(tdata)
    for i, a in enumerate(ids):
        ta, cxa, bya, la = tdata[a]
        for b in ids[i + 1:]:
            tb, cxb, byb, lb = tdata[b]
            common = np.intersect1d(np.round(ta, 2), np.round(tb, 2))
            if len(common) < 2:
                continue
            ia = np.searchsorted(np.round(ta, 2), common)
            ib = np.searchsorted(np.round(tb, 2), common)
            same_lane = np.array([la[p] == lb[q] for p, q in zip(ia, ib)])
            lead = bya[ia] - byb[ib]
            for src, dst, mask in ((a, b, same_lane & (lead > AHEAD_MARGIN)),
                                   (b, a, same_lane & (-lead > AHEAD_MARGIN))):
                for s, e in _runs(common, mask):
                    k = int(np.searchsorted(common, s))
                    G.add_edge(src, dst, key="closer_to_camera_same_lane", t=s, t_end=e, lane=la[ia[k]])
            dist = np.hypot(cxa[ia] - cxb[ib], bya[ia] - byb[ib])
            for s, e in _runs(common, dist < NEAR_DIST):
                G.add_edge(a, b, key="near", t=s, t_end=e)

    # ── temporal chain: events + anchors in time order ──────────────────────
    timeline = sorted(events + [(t, a) for a, t in anchors.items()],
                      key=lambda x: (x[0], x[1].startswith("ev:")))
    for (t1, a), (t2, b) in zip(timeline, timeline[1:]):
        if abs(t1 - t2) < 1e-6 and a.startswith("ev:") and b.startswith("ev:"):
            G.add_edge(a, b, key="simultaneous_with")
        else:
            G.add_edge(a, b, key="before")

    # ── aggregates ──────────────────────────────────────────────────────────
    for cls, tids in class_tracks.items():
        aid = f"agg:count:{cls}"
        _add(G, aid, "Aggregate", f"number of distinct {cls}s seen",
             attrs=[["distinct_count", len(tids)]])
        G.add_edge("clip", aid, key="has_aggregate")
    vehicle_tids = set().union(*[class_tracks[c] for c in C.VEHICLE_CLASSES if c in class_tracks]) \
        if class_tracks else set()
    _add(G, "agg:count:vehicle", "Aggregate", "number of distinct vehicles seen",
         attrs=[["distinct_count", len(vehicle_tids)]])
    G.add_edge("clip", "agg:count:vehicle", key="has_aggregate")
    for name, _, _ in zcfg["depth"] + zcfg["lateral"]:
        best, best_t = 0, None
        for tk in sorted(occupancy):
            n = len(occupancy[tk][name] & vehicle_tids)
            if n > best:
                best, best_t = n, tk
        aid = f"agg:max_in:{name}"
        attrs = [["max_simultaneous_vehicles", best]]
        if best_t is not None:
            attrs.append(["first_reached_at_s", round(best_t, 1)])
        _add(G, aid, "Aggregate", f"most vehicles at once in the {zlabel.get(name, name)}",
             attrs=attrs)
        G.add_edge(aid, f"zone:{name}", key="about")
        G.add_edge("clip", aid, key="has_aggregate")
    return G


# ── serialisation ──────────────────────────────────────────────────────────

def save_graph(G, path):
    data = nx.node_link_data(G, edges="edges")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_graph(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")


def graph_stats(G):
    from collections import Counter
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
            "node_types": dict(Counter(d["ntype"] for _, d in G.nodes(data=True))),
            "relations": dict(Counter(k for _, _, k in G.edges(keys=True)))}
