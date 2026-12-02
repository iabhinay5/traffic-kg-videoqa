"""
kg -- the SINGLE STORED KG of a clip (2026-11-23) and the renderers of all text views R2..R10.

    perception (tracks, scene_state, static_auto)  --build-->  kg.json  --view-->  R2 .. R10 text files

kg.json is the R10 property graph (Neo4j data model: labelled nodes + typed relationships with properties),
extended so that every view can be rendered from it alone:
  - static lines stored verbatim as ordered fact nodes (SceneObject / Weather / ClipFact)
  - object facts as node properties (parked, zone path, image lanes, movement, road-map facts road_*)
  - positions every STEP s as (object)-[AT {t, lane, x, y}]->(zone) relationships (the snapshot layer)
  - airplanes (server rv38) as Aircraft nodes in zone 'sky' -- positive facts only, never 'no plane'
R10_graph.json / R10_neo4j.txt are the R10 VIEW of it (AT relationships and extra properties left out), so the
R10 reading format is unchanged. kg.cypher loads the full KG into Neo4j. R1 (the old graph) is not a view of this
KG: it stays the baseline, written by replab.py.

  python kg.py --pack $KG_DATA/rep_pack2 --clip Set_28__clip_000 --out $KG_DATA/outputs/rep_compare
(run scene_state.py and replab.py for the clip first; replab.py writes R1 and the check sheets)
  python kg.py --render_only --clip Set_28__clip_000 --out $KG_DATA/outputs/rep_compare     # views from kg.json only
"""

import argparse
import json
from pathlib import Path

import replab as RL
import reps_more as RM

KG_VERSION = "kg-1 (2026-11-23)"
VIEWS = [("R4_tables", RM.r4), ("R5_narrative", RM.r5), ("R6_event_graph", RM.r6), ("R7_snapshots", RM.r7),
         ("R8_grid", RM.r8), ("R9_json", RM.r9)]


def _plain(o):
    """numpy scalars -> Python (json.dump default)."""
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))


# ── build: live facts -> stored KG ─────────────────────────────────────────

def to_kg(S, clip):
    nodes, rels = RM.graph_model(S, clip)
    N = {n["id"]: n for n in nodes}
    N["clip"]["props"]["has_road_map"] = bool(S["bev"])
    for i, s in enumerate(S["static"]):                     # every static line, verbatim and in order
        nid = f"st{i}"
        if nid in N:
            N[nid]["props"].update(text=s, order=i)
        else:                                                # location head, time of day, zones note, light rule
            nodes.append({"id": nid, "label": "ClipFact", "props": {"text": s, "order": i}})
            rels.append(("clip", "HAS", nid, {}))
    for k, f in S["F"].items():
        p = N[f"o{k}"]["props"]
        if S["col"].get(k):
            p["colour_share"] = S["col"][k][1]
        p.update(parked=bool(f["parked"]), move=f["move"], maybe_fixture=bool(f["maybe_fixture"]),
                 leaves_view=bool(f["leaves_view"]), path=list(f["path"]), lanes=list(f["lanes"]))
        if f.get("detected_by"):                              # airplanes: which rv38 run(s) saw them
            p["detected_by"] = f["detected_by"]
        for kk, v in (f.get("road") or {}).items():
            p[f"road_{kk}"] = v
    for j, st in enumerate(S["states"]):
        N[f"l{j}"]["props"]["kind"] = st["kind"]
    for t in sorted(S["snaps"]):
        for k, v in S["snaps"][t].items():
            rels.append((f"o{k}", "AT", f"z_{v['zone']}", {"t": t, "lane": v["lane"], "x": v["cx"], "y": v["by"]}))
    return {"version": KG_VERSION, "clip": clip, "nodes": nodes,
            "rels": [{"from": a, "type": r, "to": b, "props": p} for a, r, b, p in rels]}


# ── view: stored KG -> the fact view S every renderer reads ────────────────

def view(kg):
    N = {n["id"]: n for n in kg["nodes"]}
    clip = N["clip"]["props"]
    S = {"dur": clip["duration_s"], "light": clip["lighting"], "bev": True if clip.get("has_road_map") else None,
         "static": [n["props"]["text"] for n in sorted((n for n in kg["nodes"] if "text" in n["props"]),
                                                       key=lambda n: n["props"]["order"])],
         "T": {}, "col": {}, "F": {}, "states": [], "snaps": {}}
    for n in kg["nodes"]:
        p = n["props"]
        if n["label"] in ("Vehicle", "Person", "Aircraft"):
            k = p["id"]
            S["T"][k] = {"type": p["type"]}
            if "colour" in p:
                S["col"][k] = (p["colour"], p.get("colour_share"))
            road = {kk[5:]: v for kk, v in p.items() if kk.startswith("road_")}
            S["F"][k] = {"first": p["seen_from"], "last": p["seen_to"], "parked": p["parked"], "path": p["path"],
                         "lanes": p["lanes"], "move": p["move"], "enters": {}, "leaves_view": p["leaves_view"],
                         "maybe_fixture": p["maybe_fixture"], "road": road or None}
        elif n["label"] == "TrafficLight":
            S["states"].append({"kind": p["kind"], "name": p["name"], "timeline": [], "_id": n["id"]})
    lights = {st["_id"]: st for st in S["states"]}
    oid = lambda nid: N[nid]["props"]["id"]
    for r in kg["rels"]:
        if r["type"] == "ENTERS":
            S["F"][oid(r["from"])]["enters"][N[r["to"]]["props"]["name"]] = r["props"]["t"]
        elif r["type"] == "HAS_STATE":
            ls = N[r["to"]]["props"]
            lights[r["from"]]["timeline"].append({"from": ls["from_s"], "to": ls["to_s"], "state": ls["colour"]})
        elif r["type"] == "AT":
            p = r["props"]
            S["snaps"].setdefault(p["t"], {})[oid(r["from"])] = {
                "zone": N[r["to"]]["props"]["name"], "lane": p["lane"], "by": p["y"], "cx": p["x"]}
    for st in S["states"]:
        del st["_id"]
    return S


def render(S, clip):
    """All text views of the KG: {name: lines}, plus the R10 graph view (dict)."""
    out = {"R2_layered": RL.r2_text(S), "R3_frame_diff": RL.r3_text(S)}
    for name, fn in VIEWS:
        out[name] = fn(S)
    out["R10_neo4j"], g10 = RM.r10(S, clip)
    return out, g10


def cypher(kg):
    q = lambda v: "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'" if isinstance(v, str) else json.dumps(v)
    props = lambda d: "{" + ", ".join(f"{k}: {q(v)}" for k, v in d.items()) + "}"
    L = [f"// stored KG of {kg['clip']} ({kg['version']}): {len(kg['nodes'])} nodes, {len(kg['rels'])} relationships"]
    L += [f"CREATE ({n['id']}:{n['label']} {props(n['props'])})" for n in kg["nodes"]]
    L += [f"CREATE ({r['from']})-[:{r['type']} {props(r['props'])}]->({r['to']})" if r["props"] else
          f"CREATE ({r['from']})-[:{r['type']}]->({r['to']})" for r in kg["rels"]]
    return L


def write_views(kg_path):
    """Render every view from the stored file only."""
    kg = json.load(open(kg_path, encoding="utf-8"))
    out_dir = Path(kg_path).parent
    views, g10 = render(view(kg), kg["clip"])
    for name, lines in views.items():
        (out_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    json.dump(g10, open(out_dir / "R10_graph.json", "w"), indent=1)
    (out_dir / "kg.cypher").write_text("\n".join(cypher(kg)), encoding="utf-8")
    return kg, views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--static", choices=["manual", "auto"], default="auto")
    ap.add_argument("--render_only", action="store_true", help="only render the views from an existing kg.json")
    args = ap.parse_args()
    kg_path = Path(args.out) / args.clip / "kg.json"
    if not args.render_only:
        if not args.pack:
            raise SystemExit("--pack is needed to build the KG")
        S = RM.shared(args.pack, args.clip, args.out, args.static)
        kg = to_kg(S, args.clip)
        json.dump(kg, open(kg_path, "w", encoding="utf-8"), indent=1, default=_plain)
    kg, views = write_views(kg_path)
    labels = {}
    for n in kg["nodes"]:
        labels[n["label"]] = labels.get(n["label"], 0) + 1
    print(f"{args.clip}: kg.json {len(kg['nodes'])} nodes {labels}, {len(kg['rels'])} relationships; "
          + ", ".join(f"{k} {sum(len(l) for l in v)}" for k, v in views.items()))


if __name__ == "__main__":
    main()
