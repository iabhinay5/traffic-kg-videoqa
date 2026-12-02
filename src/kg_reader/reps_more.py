"""
reps_more -- more ways to STORE / PRESENT the same video facts (2026-11-16, for the representation comparison).

Every format below is built from exactly the same facts as R2 / R3 (replab.py: detector tracks -> per-object facts,
snapshots, automatic static layer, sky, traffic-light state timelines), so only the FORM differs, except R7 / R8,
which deliberately drop information to test what it is worth.

  R4 tables        one row per object + one row per light + static list (relational / spreadsheet style)
  R5 narrative     a short chronological story in plain sentences
  R6 event graph   events and states as time intervals + Allen relations between them (before / meets /
                   overlaps / during / starts / finishes / equals): formal temporal reasoning style
  R7 snapshots     dense per-second snapshots (who is where, who is in front of whom) and NOTHING derived:
                   spatial-only (Anwar idea 1 without a temporal layer)
  R8 grid          symbolic timeline: one row per object, one zone code per second (B/M/F, '.' = not visible),
                   one row per light (R/A/G); a legend explains the codes
  R9 json          the layered representation as JSON (machine-readable storage)

Since 2026-11-23 these are RENDERERS of the single stored KG (kg.py: kg.json -> view S -> R2..R10);
shared() builds the live facts that kg.py stores.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import replab as RL

ALLEN_MAX = 25        # cap on listed interval relations (largest objects / events first)


def shared(pack, clip, out_root, static="auto"):
    RL.STATIC_MODE = static
    rec, geo, qs, graph, video = RL.load(pack, clip)
    dur = float(rec.get("duration", 10.0))
    T = RL.tracks_of(rec)
    col, _ = RL.colours(video, T, rec)
    col = {k: v for k, v in col.items() if v[0]}
    bev = RL.bev_for(clip.split("__")[0], rec["width"], rec["height"])
    F = RL.track_facts(T, geo, dur, bev)
    ss_p = Path(out_root) / clip / "scene_state.json"
    ss = json.load(open(ss_p)) if ss_p.exists() else {}
    sky = ss.get("sky", {})
    light = RL.light_level(sky, rec.get("pixel", {}))
    if light != "daylight":
        col = {}
    static = RL.r2_static(rec, dur, sky, ss.get("states", [])) + (
        [f"sky and weather in this clip: {sky.get('weather', 'no weather statement')}; "
         f"sky {sky['sky_colour']}, {sky['cloud_cover']}"] if sky else [])
    # positions every STEP s (stored in kg.json as AT relations; all snapshot-based views read only these)
    snaps = {round(float(t), 3): RL.snapshot(T, geo, t) for t in np.arange(0, dur + 1e-6, RL.STEP)}
    T = dict(T)                                             # airplanes (rv38) join as objects in zone 'sky'
    RL.add_sky(T, F, snaps, RL.sky_planes(clip), dur)
    return dict(rec=rec, geo=geo, T=T, col=col, F=F, dur=dur, static=static, states=ss.get("states", []),
                light=light, bev=bev, snaps=snaps, graph=graph)


def desc(S, k):
    return RL.name(k, S["T"], S["col"])


def movement(S, k):
    f = S["F"][k]
    rd = f.get("road")
    if f["parked"]:
        return "standing still (parked or waiting)"
    if rd and rd["heading"] != "stationary" and f["move"] != "moves a little":
        m = f"{rd['heading']} ({rd['carriageway']})"
        if rd.get("turn"):
            m += f"; {rd['turn']}"
        if rd.get("lane_change"):
            m += f"; changes {rd['lane_change']}"
        return m
    return f["move"]


def events(S):
    """(t, text) for appear / enter zone / leave view per object, and light changes."""
    ev = []
    for k, f in S["F"].items():
        ev.append((f["first"], f"{desc(S, k)} first seen in the {f['path'][0]}"))
        for z, t in f["enters"].items():
            ev.append((t, f"{desc(S, k)} enters the {z}"))
        if f["leaves_view"]:
            ev.append((f["last"], f"{desc(S, k)} leaves the view (last in the {f['path'][-1]})"))
    for st in S["states"]:
        for i, r in enumerate(st["timeline"]):
            ev.append((r["from"], f"{st['kind'].replace('_', ' ')} '{st['name']}' "
                                  + ("is" if i == 0 else "turns") + f" {r['state']}"))
    return sorted(ev, key=lambda e: (e[0], e[1]))


# ── R4 tables ──────────────────────────────────────────────────────────────

def r4(S):
    L = ["STATIC"] + [f"- {s}" for s in S["static"]]
    L += ["", "OBJECTS", "| id | type | colour | seen (s) | movement | zones in order |",
          "|---|---|---|---|---|---|"]
    for k in sorted(S["F"], key=lambda k: S["F"][k]["first"]):
        f = S["F"][k]
        L.append(f"| #{k} | {S['T'][k]['type']} | {S['col'].get(k, ('-',))[0]} | {f['first']:g}-{f['last']:g} | "
                 f"{movement(S, k)} | {' > '.join(f['path'])} |")
    if S["states"]:
        L += ["", "TRAFFIC LIGHTS", "| light | state over time |", "|---|---|"]
        L += [f"| {st['name']} | " + ", ".join(f"{r['state']} {r['from']:g}-{r['to']:g}s" for r in st["timeline"]) + " |"
              for st in S["states"]]
    return L


# ── R5 narrative ───────────────────────────────────────────────────────────

def r5(S):
    F, dur = S["F"], S["dur"]
    first = [k for k in F if F[k]["first"] <= 0.3]
    text = [" ".join(S["static"])]
    if first:
        text.append("At the start, " + ", ".join(f"{desc(S, k)} is in the {F[k]['path'][0]}" for k in
                                                  sorted(first, key=lambda k: F[k]["first"])) + ".")
    else:
        text.append("At the start, no vehicle or person is detected.")
    for t, e in events(S):
        if t <= 0.3 and ("first seen" in e or " is " in e):
            if " is " in e:
                text.append(f"At the start, the {e}.")
            continue
        text.append(f"At {t:g} s, {e}.")
    moved = [k for k in F if not F[k]["parked"]]
    for k in sorted(moved, key=lambda k: F[k]["first"]):
        text.append(f"Overall, {desc(S, k)} {movement(S, k)}.")
    still = [desc(S, k) for k in F if F[k]["parked"]]
    if still:
        text.append(f"{', '.join(still)} {'stays' if len(still) == 1 else 'stay'} still the whole time.")
    text.append(f"The clip ends at {dur:g} s.")
    return [" ".join(text)]


# ── R6 event graph with Allen relations ───────────────────────────────────

def allen(a, b, eps=0.25):
    (s1, e1), (s2, e2) = a, b
    if e1 < s2 - eps:
        return "before"
    if abs(e1 - s2) <= eps and e1 - s1 > eps and e2 - s2 > eps:
        return "meets"
    if abs(s1 - s2) <= eps and abs(e1 - e2) <= eps:
        return "equals"
    if abs(s1 - s2) <= eps:
        return "starts with" if e1 < e2 else "is started by"
    if abs(e1 - e2) <= eps:
        return "finishes with" if s1 > s2 else "is finished by"
    if s1 > s2 and e1 < e2:
        return "during"
    if s1 < s2 and e1 > e2:
        return "contains"
    if s1 < s2 < e1 < e2:
        return "overlaps"
    return None


def r6(S):
    iv = []                                           # (name, (start, end), weight)
    for k, f in S["F"].items():
        iv.append((f"{desc(S, k)} visible", (f["first"], f["last"]), min(1.0, (f["last"] - f["first"]) / 10)))
        for z, t in f["enters"].items():
            iv.append((f"{desc(S, k)} enters {z}", (t, t), 3.0))
    for st in S["states"]:
        for r in st["timeline"]:
            iv.append((f"light '{st['name']}' {r['state']}", (r["from"], r["to"]), 5.0))
    L = ["STATIC"] + [f"- {s}" for s in S["static"]]
    L += ["", "EVENTS AND STATES (interval in seconds)"] + [f"E{i + 1}: {n} [{a:g}, {b:g}]" for i, (n, (a, b), _) in
                                                            enumerate(sorted(iv, key=lambda x: x[1]))]
    ids = {n: f"E{i + 1}" for i, (n, _, _) in enumerate(sorted(iv, key=lambda x: x[1]))}
    rel = []
    top = sorted(iv, key=lambda x: -x[2])[:16]       # light states and zone entries first
    for i, (n1, a, _) in enumerate(top):
        for n2, b, _ in top[i + 1:]:
            if n1.endswith(" visible") and n2.endswith(" visible"):
                continue                              # visibility vs visibility says little
            r = allen(a, b) if a[0] <= b[0] else allen(b, a)
            if r and r != "before":                   # "before" is implied by the interval list
                x, y = (n1, n2) if a[0] <= b[0] else (n2, n1)
                rel.append(f"{ids[x]} {r} {ids[y]}  ({x} | {y})")
    L += ["", "TEMPORAL RELATIONS (Allen; 'before' omitted, it follows from the times)"] + rel[:ALLEN_MAX]
    return L


# ── R7 dense snapshots only ────────────────────────────────────────────────

def r7(S):
    L = ["STATIC"] + [f"- {s}" for s in S["static"]] + ["", "SNAPSHOTS (every second; positions only)"]
    for t in np.arange(0, S["dur"], 1.0):
        s = RL.snap(S, t)
        who = "; ".join(f"{desc(S, k)}: {v['zone']}, {v['lane']}" for k, v in sorted(s.items())) or "nothing detected"
        fr = ", ".join(f"#{a} in front of #{b}" for a, b in sorted(RL.in_front_pairs(s)))
        lights = "; ".join(f"light '{st['name']}' {next((r['state'] for r in st['timeline'] if r['from'] <= t < r['to']), '?')}"
                           for st in S["states"])
        L.append(f"t={t:g}s: {who}" + (f" | {fr}" if fr else "") + (f" | {lights}" if lights else ""))
    return L


# ── R8 grid timeline ───────────────────────────────────────────────────────

def r8(S):
    secs = np.arange(0, S["dur"], 1.0)
    code = {"background": "B", "midground": "M", "foreground": "F", "sky": "S"}
    L = ["STATIC"] + [f"- {s}" for s in S["static"]]
    L += ["", "GRID: one column per second (0..%d s). Objects: B = background (far), M = midground, "
              "F = foreground (near the camera), . = not visible. Lights: R = red, A = amber, G = green, . = off."
          % (len(secs) - 1) + (" S = in the sky." if any(f["path"] == ["sky"] for f in S["F"].values()) else ""),
          "second:      " + " ".join(f"{int(t) % 10}" for t in secs)]
    for k in sorted(S["F"], key=lambda k: S["F"][k]["first"]):
        row = []
        for t in secs:
            s = RL.snap(S, t)
            row.append(code.get(s[k]["zone"], "?") if k in s else ".")
        L.append(f"{desc(S, k)[:22]:<22} " + " ".join(row) + ("  (still)" if S["F"][k]["parked"] else ""))
    for st in S["states"]:
        row = []
        for t in secs:
            v = next((r["state"] for r in st["timeline"] if r["from"] <= t < r["to"]), "dark")
            row.append({"red": "R", "amber": "A", "green": "G"}.get(v, "."))
        L.append(f"light {st['name'][:16]:<16} " + " ".join(row))
    return L


# ── R9 json ────────────────────────────────────────────────────────────────

def r9(S):
    doc = {"static": S["static"],
           "objects": [{"id": k, "type": S["T"][k]["type"], "colour": S["col"].get(k, (None,))[0],
                        "seen_s": [S["F"][k]["first"], S["F"][k]["last"]], "movement": movement(S, k),
                        "zones_in_order": S["F"][k]["path"], "enters": S["F"][k]["enters"],
                        "leaves_view": S["F"][k]["leaves_view"]}
                       for k in sorted(S["F"], key=lambda k: S["F"][k]["first"])],
           "lights": [{"name": st["name"], "timeline": st["timeline"]} for st in S["states"]],
           "events": [{"t": t, "event": e} for t, e in events(S)]}
    return [json.dumps(doc, separators=(",", ":"))]


# ── R10 Neo4j property graph ───────────────────────────────────────────────

def graph_model(S, clip):
    """Property graph of the clip: nodes + relationships with time properties (the Neo4j data model)."""
    nodes, rels = [], []

    def node(nid, label, **props):
        nodes.append({"id": nid, "label": label, "props": props})

    node("clip", "Clip", name=clip, duration_s=S["dur"], lighting=S["light"])
    loc_head = next((s for s in S["static"] if s.startswith("location") or s.startswith("camera ")), clip.split("__")[0])
    node("loc", "Location", name=loc_head.split(";")[0])
    rels.append(("clip", "FILMED_AT", "loc", {}))
    for i, s in enumerate(S["static"]):
        if s.startswith(("location", "camera ", "image zones", "time of day", "traffic lights")):
            continue
        key, _, val = s.partition(":")
        node(f"st{i}", "SceneObject" if not key.startswith("sky") else "Weather", kind=key.strip(), desc=val.strip()[:120])
        rels.append(("loc" if not key.startswith("sky") else "clip", "HAS", f"st{i}", {}))
    for z in ("background", "midground", "foreground") + (("sky",) if any(f["path"] == ["sky"] for f in S["F"].values()) else ()):
        node(f"z_{z}", "Zone", name=z)
    rels.append(("z_foreground", "NEARER_THAN", "z_midground", {}))
    rels.append(("z_midground", "NEARER_THAN", "z_background", {}))
    for k, f in S["F"].items():
        nid = f"o{k}"
        props = {"id": k, "type": S["T"][k]["type"], "seen_from": f["first"], "seen_to": f["last"],
                 "movement": movement(S, k)}
        if S["col"].get(k):
            props["colour"] = S["col"][k][0]
        node(nid, {"person": "Person", "airplane": "Aircraft"}.get(S["T"][k]["type"], "Vehicle"), **props)
        rels.append(("clip", "CONTAINS", nid, {"from": f["first"], "to": f["last"]}))
        rels.append((nid, "FIRST_SEEN_IN", f"z_{f['path'][0]}", {"t": f["first"]}))
        for z, t in f["enters"].items():
            rels.append((nid, "ENTERS", f"z_{z}", {"t": t}))
        if f["leaves_view"]:
            rels.append((nid, "LEAVES_VIEW_FROM", f"z_{f['path'][-1]}", {"t": f["last"]}))
    # who is in front of whom (same image lane), as time intervals from the 1-s snapshots
    runs = {}
    for t in np.arange(0, S["dur"], 1.0):
        for a, b in sorted(RL.in_front_pairs(RL.snap(S, t))):     # sorted: set order changed run to run
            runs.setdefault((a, b), []).append(float(t))
    for (a, b), ts in runs.items():
        rels.append((f"o{a}", "IN_FRONT_OF", f"o{b}", {"from": min(ts), "to": max(ts) + 1.0}))
    for j, st in enumerate(S["states"]):
        lid = f"l{j}"
        props = {"name": st["name"]}
        if st.get("kind") == "traffic_light" and st.get("timeline"):    # see RL.light_rule_lines
            props.update(faces="camera", controls="traffic moving away from the camera")
        node(lid, "TrafficLight", **props)
        rels.append(("loc", "HAS", lid, {}))
        prev = None
        for i, r in enumerate(st["timeline"]):
            sid = f"l{j}s{i}"
            node(sid, "LightState", colour=r["state"], from_s=r["from"], to_s=r["to"])
            rels.append((lid, "HAS_STATE", sid, {"from": r["from"], "to": r["to"]}))
            if prev:
                rels.append((prev, "NEXT", sid, {"t": r["from"]}))
            prev = sid
    return nodes, rels


def r10(S, clip):
    nodes, rels = graph_model(S, clip)
    q = lambda v: "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'" if isinstance(v, str) else json.dumps(v)
    props = lambda d: "{" + ", ".join(f"{k}: {q(v)}" for k, v in d.items()) + "}"
    L = [f"// Neo4j property graph of {clip}: {len(nodes)} nodes, {len(rels)} relationships.",
         "// Paste into Neo4j Browser (or cypher-shell) to load it; then e.g.",
         "//   MATCH (v:Vehicle)-[e:ENTERS]->(:Zone {name:'foreground'}), (:TrafficLight)-[s:HAS_STATE]->(ls:LightState)",
         "//   WHERE s.from <= e.t < s.to RETURN v.id, e.t, ls.colour"]
    L += [f"CREATE ({n['id']}:{n['label']} {props(n['props'])})" for n in nodes]
    L += [f"CREATE ({a})-[:{r} {props(p)}]->({b})" if p else f"CREATE ({a})-[:{r}]->({b})" for a, r, b, p in rels]
    return L, {"nodes": nodes, "rels": [{"from": a, "type": r, "to": b, "props": p} for a, r, b, p in rels]}


def main():
    raise SystemExit("2026-11-23: R2-R10 are rendered from the stored KG: python kg.py --pack .. --clip .. --out ..")


if __name__ == "__main__":
    main()
