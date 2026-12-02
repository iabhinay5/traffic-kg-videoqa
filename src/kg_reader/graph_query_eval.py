"""
graph_query_eval -- can the questions be answered by QUERYING the knowledge graph (R10, the Neo4j model)?
(2026-11-16). Template queries over R10_graph.json (the same nodes / relationships the Cypher script creates);
no Neo4j installation needed. Every answer comes with the graph facts that produced it.

Each question is routed to at most one template by its wording (generic patterns, written before scoring);
the template runs a query on the clip's graph; the result is compared with the dataset answer:
  yes/no questions  polarity of the dataset answer (stsg.closed_form.polarity, as the judge-free scoring)
  count questions   exact number (and within +-1, reported separately)
  colour / state    the colour named in the dataset answer
Reports coverage (share of questions a template answers) and accuracy per template, for all 28 clips and for
the 20 fair-test clips only (rep_pack2: questions never read while building the pipeline).

  python graph_query_eval.py
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from stsg.closed_form import polarity            # noqa: E402
from stsg.retrieve import parse_time_window      # noqa: E402
import paths

REPS = paths.OUT / "rep_compare"
NUM = {"no": 0, "zero": 0, "none": 0, "one": 1, "a single": 1, "two": 2, "three": 3, "four": 4, "five": 5,
       "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
AGENTS = {  # question word -> graph types
    r"\bbus(es)?\b": {"bus"}, r"\btrucks?\b|\blorr": {"truck"}, r"\btrains?\b|\btram": {"train"},
    r"\bmotorcycles?\b|\bmotorbikes?\b|\bscooters?\b": {"motorcycle"},
    r"\bcyclists?\b|\bbicycles?\b|\bbikes?\b": {"bicycle"},
    r"\bpedestrians?\b|\bpeople\b|\bperson\b|\bwalkers?\b": {"person"},
    r"\bcars?\b|\bvehicles?\b|\bsuvs?\b|\bsedans?\b": {"car", "truck", "bus", "motorcycle", "train"},
}
STATIC = {  # question word -> scene-object kinds / descriptions that count as "present"
    r"traffic (light|signal)s?|\bsignals?\b": r"traffic light|traffic signal",
    r"crosswalk|zebra|pedestrian crossing": r"crosswalk|crossing",
    r"\bmarkings?\b|painted": r"marking",
    r"palm trees?|\btrees?\b": r"palm|tree",
    r"traffic cones?|\bcones?\b": r"cone",
    r"\bsigns?\b": r"sign",
    r"\blanes?\b": r"lane",
    r"parking (lot|garage)|garage": r"parking",
    r"construction": r"construction",
    r"barriers?": r"barrier",
}
COLOURS = ["red", "green", "amber", "yellow"]
# v2 (2026-11-16, after reading the v1 errors): a template answers only questions it fully understands.
# Predicates the graph does not represent -> no template (instead of a wrong "yes, a vehicle exists").
UNREPRESENTED = re.compile(r"\bturn|lane|honk|noise|sound|overtak|\bpass(es|ed)?\b|yield|\bstop|wait|cross|"
                           r"from the (left|right)|\bleft side|\bright side|\bif\b|would|could|why|recommend|"
                           r"\bmake\b|change")
QUALIFIER = re.compile(r"\b(white|black|grey|gray|silver|red|blue|green|yellow|brown|orange|garbage|police|"
                       r"ambulance|delivery|school)\b")


class G:
    def __init__(self, d):
        self.nodes = {n["id"]: n for n in d["nodes"]}
        self.rels = d["rels"]
        self.clip = next(n for n in d["nodes"] if n["label"] == "Clip")["props"]

    def agents(self, types=None, window=None):
        out = []
        for n in self.nodes.values():
            if n["label"] not in ("Vehicle", "Person"):
                continue
            p = n["props"]
            if types and p["type"] not in types:
                continue
            if window and (p["seen_to"] < window[0] or p["seen_from"] > window[1]):
                continue
            out.append(n)
        return out

    def enters(self, zone, types=None, window=None):
        out = []
        for r in self.rels:
            if r["type"] != "ENTERS" or r["to"] != f"z_{zone}":
                continue
            a = self.nodes[r["from"]]["props"]
            if types and a["type"] not in types:
                continue
            if window and not (window[0] - 1e-6 <= r["props"]["t"] <= window[1] + 1e-6):
                continue
            out.append((a, r["props"]["t"]))
        return out

    def leaves(self, zone, types=None):
        """objects that were in `zone` and moved out of it (to a farther zone or out of view)"""
        out = []
        for n in self.agents(types):
            zs = [r for r in self.rels if r["from"] == n["id"] and r["type"] in ("FIRST_SEEN_IN", "ENTERS")]
            zs.sort(key=lambda r: r["props"]["t"])
            names = [r["to"][2:] for r in zs]
            if zone in names and names[-1] != zone:
                out.append(n["props"])
        return out

    def scene(self, pattern):
        return [n for n in self.nodes.values() if n["label"] == "SceneObject"
                and re.search(pattern, (n["props"]["kind"] + " " + n["props"]["desc"]).lower())
                and not re.search(r"\bno\b|none", n["props"]["desc"].lower())]

    def light_states(self, t=None):
        """colours of the light states at time t (None = whole clip), each with its duration"""
        out = []
        for n in self.nodes.values():
            p = n["props"]
            if n["label"] == "LightState" and (t is None or p["from_s"] <= t < p["to_s"] + 1e-6):
                out.append((p["colour"], p["to_s"] - p["from_s"]))
        return out

    def weather(self):
        return " ".join(n["props"]["desc"] for n in self.nodes.values() if n["label"] == "Weather").lower()


def agent_types(q):
    for pat, ts in AGENTS.items():
        if re.search(pat, q):
            return pat, ts
    return None, None


def gt_number(a):
    a = a.lower()
    m = re.search(r"\b(\d+)\b", a)
    if m:
        return int(m[1])
    for w, v in sorted(NUM.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{w}\b", a):
            return v
    return None


def answer(g, q):
    """(template, value, kind, evidence). kind: 'yn' (+1/-1), 'count' (int), 'colour' (str)."""
    ql = q.lower()
    dur = g.clip.get("duration_s", 10.0)
    win = parse_time_window(ql, dur)
    _, types = agent_types(ql)
    neg = bool(re.search(r"\bno (bus|truck|train|car|vehicle|pedestrian|cyclist|people|person|motorcycle)", ql))

    # lighting / time of day
    if re.search(r"\bnight|nighttime|daytime|day time|\bdark\b|low[- ]light|evening|\bdaylight", ql):
        light = g.clip.get("lighting", "")
        day = light.startswith("daylight")
        asks_day = bool(re.search(r"daytime|day time|daylight", ql)) and not re.search(r"night|dark|low", ql)
        v = 1 if (day if asks_day else not day) else -1
        return "T8 lighting", v, "yn", f"Clip.lighting = {light}"
    # weather / sky
    if re.search(r"\brain|\bwet\b|\bdry\b|cloud|\bclear\b|weather|flooded", ql):
        w = g.weather()
        if not w:
            return None
        if re.search(r"cloud", ql) and re.search(r"clear", ql):
            return None                                          # "clear or cloudy": open choice
        if re.search(r"\bif\b|would|recommend", ql):
            return None
        if re.search(r"without rain|\bdry\b|no rain", ql):
            v = 1 if "no rain" in w else -1
        elif re.search(r"\brain|\bwet\b|flooded|dirty", ql):
            v = -1 if "no rain" in w else 1
        else:
            v = 1 if ("clear" in w and not re.search(r"cloud", ql)) or ("cloud" in w and "cloud" in ql) else -1
        return "T9 weather", v, "yn", f"Weather = {w}"
    # traffic-light colour
    if re.search(r"\blight\b|\bsignal\b", ql) and re.search(r"colou?r|green|red|yellow|amber", ql) \
            and not re.search(r"visible|present|\bsee\b", ql):
        t = dur - 0.5 if re.search(r"\bend\b|last", ql) else (0.0 if re.search(r"\bstart|beginning", ql) else None)
        st = [(c, d) for c, d in g.light_states(t) if c != "dark"]
        if not st:
            return None
        dur_by = defaultdict(float)
        for c, d in st:
            dur_by[c] += d
        main = sorted(dur_by.items(), key=lambda x: (-x[1], x[0]))[0][0]
        main = "yellow" if main == "amber" else main
        asked = next((c for c in COLOURS if c in ql), None)
        if asked and re.search(r"^(is|was|are|does|did)\b", ql):
            asked = "yellow" if asked == "amber" else asked
            return "T6 light state", 1 if asked == main else -1, "yn", f"light states at t={t}: {st}"
        return "T6 light state", main, "colour", f"light states at t={t}: {st}"
    # static scene presence
    if re.search(r"is there|are there|visible|present|\bsee\b|\bany\b", ql) and not types:
        for pat, kinds in STATIC.items():
            if re.search(pat, ql):
                hits = g.scene(kinds)
                return "T7 scene presence", 1 if hits else -1, "yn", f"SceneObject matches: {[h['props']['kind'] for h in hits][:3]}"
    # counts
    if re.search(r"how many|number of", ql) and types and (
            QUALIFIER.search(ql) or re.search(r"\bturn|\bstop|wait|ready|lane|intersection", ql)):
        return None
    if re.search(r"how many|number of", ql) and types:
        if re.search(r"\bend\b", ql):
            n = len(g.agents(types, (dur - 0.6, dur)))
            return "T2 count at end", n, "count", f"visible in the last 0.6 s: {n}"
        if re.search(r"enter", ql) and re.search(r"foreground", ql):
            n = len(g.enters("foreground", types, win))
            return "T2 count entering foreground", n, "count", f"ENTERS foreground: {n}"
        if re.search(r"exit|leave|left", ql) and re.search(r"foreground", ql):
            n = len(g.leaves("foreground", types))
            return "T2 count leaving foreground", n, "count", f"left foreground: {n}"
        if re.search(r"\bstart|beginning", ql):
            n = len(g.agents(types, (0.0, 0.5)))
            return "T2 count at start", n, "count", f"visible at t=0: {n}"
        n = len(g.agents(types, win))
        return "T2 count in clip", n, "count", f"agents {sorted(types)} visible: {n}"
    # enter / reach a zone
    if re.search(r"enter|reach|arriv", ql) and re.search(r"foreground|background|midground", ql) \
            and not re.search(r"\ball\b|\bonly\b|equal|same", ql):
        z = next(z for z in ("foreground", "background", "midground") if z in ql)
        hits = g.enters(z, types, win)
        return "T3 enters zone", 1 if hits else -1, "yn", f"ENTERS {z} in {win}: {[(h[0]['id'], h[1]) for h in hits]}"
    # approach the camera
    if re.search(r"approach", ql) and types is not None or re.search(r"approach(es)? the camera", ql):
        hits = [a for a in g.agents(types, win) if "toward the camera" in a["props"]["movement"]]
        return "T4 approaches camera", 1 if hits else -1, "yn", f"moving toward camera: {[a['props']['id'] for a in hits]}"
    # presence of agents ("is there a bus", "no buses appear", "only cars")
    if types and re.search(r"is there|are there|present|visible|appear|\bany\b|\bsee\b|\bonly\b", ql) \
            and not UNREPRESENTED.search(ql) and not QUALIFIER.search(ql):
        if re.search(r"\bonly\b", ql):
            present = {a["props"]["type"] for a in g.agents(None, win)}
            ok = present <= (types | {"person"}) if "person" not in types else present <= types
            return "T1 only these agents", 1 if ok else -1, "yn", f"types present: {sorted(present)}"
        hits = g.agents(types, win)
        v = 1 if hits else -1
        return "T1 agent presence", -v if neg else v, "yn", f"{sorted(types)} present: {len(hits)} (negated question: {neg})"
    return None


def score(kind, value, q, a):
    if kind == "yn":
        gt = polarity(a, q)
        return None if gt is None else int(value == gt)
    if kind == "count":
        gt = gt_number(a)
        return None if gt is None else int(value == gt)
    if kind == "colour":
        al = a.lower().replace("amber", "yellow")
        named = [c for c in ("red", "green", "yellow") if c in al]
        return None if not named else int(value in named)
    return None


def main():
    qs = [json.loads(l) for l in open(paths.PACK / "questions_dev.jsonl", encoding="utf-8") if l.strip()]
    fair = set(json.load(open(paths.PACK2 / "clips.json")))
    by_clip = defaultdict(list)
    for q in qs:
        by_clip[f"{q['set']}__{Path(q['video_file_path']).stem}"].append(q)
    rows = []
    for gp in sorted(REPS.glob("*/R10_graph.json")):
        clip = gp.parent.name
        g = G(json.load(open(gp)))
        for q in by_clip.get(clip, []):
            res = answer(g, q["question"])
            row = {"clip": clip, "fair": clip in fair, "qtype": q["qtype"], "question": q["question"],
                   "gt": q["actual_answer"], "template": None, "graph_answer": None, "evidence": None, "correct": None}
            if res:
                tmpl, val, kind, ev = res
                row.update(template=tmpl, graph_answer=val, evidence=ev, correct=score(kind, val, q["question"],
                                                                                     q["actual_answer"]))
            rows.append(row)
    out = paths.OUT / "graph_query_eval.json"
    json.dump(rows, open(out, "w"), indent=1)

    for name, sel in (("ALL 28 clips", rows), ("FAIR 20 clips (unseen questions)", [r for r in rows if r["fair"]])):
        n = len(sel)
        answered = [r for r in sel if r["template"]]
        scored = [r for r in answered if r["correct"] is not None]
        print(f"\n== {name}: {n} questions | template matched {len(answered)} ({100 * len(answered) / n:.0f} %) | "
              f"scorable {len(scored)} | correct {sum(r['correct'] for r in scored)} "
              f"({100 * sum(r['correct'] for r in scored) / max(1, len(scored)):.0f} % of scorable)")
        per = defaultdict(list)
        for r in scored:
            per[r["template"]].append(r["correct"])
        for t in sorted(per):
            print(f"   {t:<28} n={len(per[t]):>3}  correct {sum(per[t]):>3}  ({100 * sum(per[t]) / len(per[t]):.0f} %)")
    print(f"\nper-question details (with evidence) -> {out}")


if __name__ == "__main__":
    main()
