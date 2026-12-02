"""
Question-conditioned subgraph retrieval over the STSG. No router in the main method.

retrieve(G, question) runs five steps:
  1. entity linking     question spans -> graph nodes (lexicon, plus optional embedding linker);
                        agent / event / count / time cues decide whether the dynamic part of the
                        graph (tracks, events, aggregates, time anchors) is in play at all
  2. temporal parsing   "before 00:06", "last three seconds", "after 00:04", ...
  3. traversal          k-hop expansion from the linked nodes (the Clip hub is never traversed),
                        restricted to the agent classes the question names
  4. ranking            graph distance + matches to the linked event kind / zone; events outside
                        the question's time window are dropped
  5. serialisation      (subject, relation, object, time) triples for the top nodes, the relations
                        among them (agent-agent, agent-layout, MUTCD knowledge), and closed-world
                        negatives for linked things with no match

route: None for the main method. A route ("BU"/"Atr"/"ER"/"RR"/"CI") restricts node types via
config.ROUTE_SCHEMA — used only by the learned-router ablation.
Ablation switches (default on): use_temporal, use_traversal, use_relations; embed_linker optional.
"""

from collections import deque
from dataclasses import dataclass, field
import re

from . import config as C

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_NUM = r"(\d+(?:\.\d+)?|" + "|".join(NUM_WORDS) + r")"
_TS = r"(\d{1,2}):(\d{2})"

LEXICON = {
    "zone:foreground": [r"foreground", r"bottom of the (?:frame|shot|screen|image|view)",
                        r"(?:closest|nearest) (?:part|point|area|section)", r"(?:near|close to|front of|in front of) the camera",
                        r"front of the (?:camera )?view", r"\bimmediate\b", r"under the camera"],
    "zone:background": [r"background", r"\bfar\b", r"distan(?:t|ce)", r"horizon", r"top of the (?:frame|shot)"],
    "zone:midground": [r"middle distance", r"midground", r"mid-ground"],
    "zone:centre": [r"cent(?:re|er|ral) lane", r"middle lane", r"traffic lane", r"\bthe lane\b", r"\blane\b"],
    "zone:left": [r"\bleft\b"],
    "zone:right": [r"\bright\b(?! (?:now|away))"],
    "t:halfway": [r"halfway", r"half-way", r"midpoint", r"middle of the (?:clip|video)", r"\b5 ?s\b"],
    "t:end": [r"clip ends", r"end of the (?:clip|video)", r"time runs out", r"video ends", r"before the end"],
    "t:start": [r"\bstart(?:s|ing)? of the (?:clip|video)", r"beginning", r"first second"],
    "facade": [r"building", r"facade", r"façade", r"edifice", r"tower", r"structure", r"\bwall",
               r"colou?r", r"\bhue\b", r"\btone\b", r"\bshade\b"],
    "road_marking": [r"marking", r"painted", r"\bpaint", r"keep[- ]clear", r"\bbox(?:ed)?\b", r"junction",
                     r"symbol", r"\bsign\b"],
    "marked_area": [r"crossing", r"\btracks?\b", r"\brail", r"keep[- ]clear", r"\bbox(?:ed)?\b"],
    "vegetation": [r"\bplant", r"\btrees?\b", r"\bpalm", r"vegetation", r"greenery", r"\bbush", r"shrub", r"foliage"],
    "scene:illumination": [r"\bnight", r"\bday(?:light|time)?\b", r"sunlight", r"natural light", r"lighting",
                           r"\blit\b", r"bright", r"\bdark", r"glare", r"\bsun\b", r"illuminat", r"low-light"],
}
# Questions about what a marking is FOR link the MUTCD knowledge nodes attached to the clip.
KNOWLEDGE_CUES = [r"function", r"purpose", r"\bserve", r"\bmean", r"\bwhy\b", r"used for", r"indicat",
                  r"\brule", r"marking", r"keep[- ]clear", r"crossing"]

# Question words -> coarse geometric classes produced by motion.classify_track.
# UDVideoQA uses "car" loosely for any vehicle ("Only a train enters the foreground"
# answers a car question), so car/vehicle cover both vehicle classes.
CUES = {
    "vehicle": ([r"\bcars?\b", r"vehicles?", r"sedan", r"\bsuv\b", r"automobile", r"\btraffic\b"],
                {"vehicle", "large_vehicle"}),
    "large vehicle (bus/truck/train)": ([r"\bbus(?:es)?\b", r"\btrucks?\b", r"lorr", r"\btrains?\b", r"tram"],
                                        {"large_vehicle"}),
    "two-wheeler": ([r"motorcycle", r"motorbike", r"scooter"], {"person_or_cyclist", "vehicle"}),
    "person or cyclist": ([r"pedestrian", r"\bperson\b", r"\bpeople\b", r"walker", r"bicycle", r"cyclist",
                           r"\bbikes?\b", r"\brider"], {"person_or_cyclist"}),
}
KIND_CUES = {
    "enters": [r"\benter", r"\breach", r"\barriv", r"get ?tos?\b", r"\bgets? to\b"],
    "appears": [r"\bappear", r"\bemerge", r"comes? into view"],
    "approaches_camera": [r"approach", r"toward(?:s)? the camera", r"coming closer"],
    "stops": [r"(?<!bus )\bstop(?!\s*(?:line|sign))", r"\bhalt", r"stationary", r"\bwait", r"\bparked\b",
              r"standstill"],
    "exits_view": [r"\bleav", r"\bexit", r"disappear"],
    "moves_away": [r"\baway from the camera", r"recede"],
}
COUNT_CUES = [r"how many", r"number of", r"\bcount", r"exactly", r"at once", r"simultaneous",
              r"\bmore than\b", r"\bfewer\b", r"\bat least\b", r"occup"]
ORDER_CUES = [r"\bfirst\b", r"\bsecond\b", r"\bbefore\b", r"\bafter\b", r"earlier", r"\blater\b",
              r"happened", r"occurred", r"\bahead\b", r"\bbehind\b", r"\bfollow", r"\bpass"]
DYNAMIC_TYPES = {"Track", "Event", "Aggregate", "TimeAnchor"}

# Edges serialised as relation triples when both ends are retrieved
RELATION_EDGES = {"closer_to_camera_same_lane", "near", "arrives_before", "passes_over", "stops_on",
                  "painted_on", "located_on_side", "instance_of", "candidate_instance_of"}


def _any(patterns, q):
    return any(re.search(p, q) for p in patterns)


def question_cues(q):
    """Agent cue names named in the question (keys of CUES)."""
    return {name for name, (pats, _) in CUES.items() if _any(pats, q)}


def agent_classes(cues):
    """Coarse classes a question is about; no agent cue means vehicles, the
    subject of almost every temporal template."""
    if not cues:
        return {"vehicle", "large_vehicle"}
    out = set()
    for c in cues:
        out |= CUES[c][1]
    return out


def _num(tok):
    return float(NUM_WORDS.get(tok, tok))


def parse_time_window(q, duration):
    """Return (lo, hi) in seconds or None. q must be lower-case."""
    m = re.search(r"between " + _TS + r" and " + _TS, q)
    if m:
        return (int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4]))
    m = re.search(r"(?:last|final|closing) " + _NUM + r" seconds?", q) or \
        re.search(r"(?:last|final) " + _NUM + r" ?s\b", q)
    if m:
        return (max(0.0, duration - _num(m[1])), duration)
    if re.search(r"(?:last|final|closing) (?:few )?(?:moments|seconds)", q):
        return (max(0.0, duration - C.LAST_WINDOW_DEFAULT), duration)
    m = re.search(r"(?:first|opening) " + _NUM + r" seconds?", q)
    if m:
        return (0.0, _num(m[1]))
    m = re.search(r"(?:before|by|until|prior to) " + _TS, q)
    if m:
        return (0.0, int(m[1]) * 60 + int(m[2]))
    m = re.search(r"after " + _TS, q)
    if m:
        return (int(m[1]) * 60 + int(m[2]), duration)
    m = re.search(r"\bat " + _TS, q)
    if m:
        t = int(m[1]) * 60 + int(m[2])
        return (max(0.0, t - 1.0), t + 1.0)
    return None


@dataclass
class Retrieval:
    text: str = ""
    triples: list = field(default_factory=list)
    anchors: list = field(default_factory=list)
    window: tuple = None
    route: str = None
    dynamic: bool = False
    n_nodes: int = 0


class EmbedLinker:
    """Links question text to node labels by sentence-embedding similarity.
    Labels repeat across clips, so their embeddings are cached by text."""

    LINKABLE = ("StaticEntity", "Layout", "Knowledge", "SceneCondition", "Zone", "TimeAnchor", "Aggregate")

    def __init__(self, model_name=C.EMBED_MODEL, threshold=C.EMBED_LINK_THRESHOLD, device=None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.threshold = threshold
        self._cache = {}

    def _emb(self, texts):
        new = [t for t in texts if t not in self._cache]
        if new:
            for t, e in zip(new, self.model.encode(new, normalize_embeddings=True)):
                self._cache[t] = e
        return [self._cache[t] for t in texts]

    def link(self, G, question, eligible):
        cands = [(n, d["label"]) for n, d in G.nodes(data=True)
                 if d["ntype"] in eligible and d["ntype"] in self.LINKABLE]
        if not cands:
            return set()
        q = self._emb([question])[0]
        embs = self._emb([lab for _, lab in cands])
        return {n for (n, _), e in zip(cands, embs) if float(q @ e) >= self.threshold}


def _short(G, n):
    d = G.nodes[n]
    if d["ntype"] == "Track":
        return f"{d['cls']}#{n.split(':', 1)[1]}"
    if d["ntype"] in ("Zone", "Knowledge"):
        return n.split(":", 1)[1]
    if d["ntype"] == "TimeAnchor":
        return f"{n.split(':', 1)[1]}({d['t']:g}s)"
    return n.replace("scene:", "").replace("agg:", "")


def _tstr(t, t_end=None):
    return f"t={t:g}s" if t_end is None or abs(t_end - t) < 1e-6 else f"t={t:g}-{t_end:g}s"


def _event_triple(G, e):
    d = G.nodes[e]
    zone = next((_short(G, v) for _, v, k in G.out_edges(e, keys=True) if k == "in_zone"), None)
    lane = next((_short(G, v) for _, v, k in G.out_edges(e, keys=True) if k == "in_lane"), None)
    obj = "camera" if d["kind"] in ("approaches_camera", "moves_away") else (zone or "-")
    extra = []
    if lane and d["kind"] == "enters":
        extra.append(f"lane={lane}")
    if d.get("vehicle_order"):
        extra.append(f"vehicle_arrival_order={d['vehicle_order']}")
    return (_short(G, d["agent"]), d["kind"], obj,
            _tstr(d["t"], d.get("t_end")) + ("; " + ", ".join(extra) if extra else ""))


def _node_triples(G, n):
    d = G.nodes[n]
    if d["ntype"] == "Event":
        return [_event_triple(G, n)]
    if d["ntype"] == "TimeAnchor":
        return [("clip", "reaches", d["label"], _tstr(d["t"]))]
    if d["ntype"] == "Knowledge":
        a = dict(d["attrs"])
        return [(_short(G, n), "means", f"{a.get('meaning')}; rule: {a.get('driver_rule')}",
                 f"MUTCD {a.get('mutcd_section')}")]
    if d["ntype"] in ("Zone", "Clip", "Track", "Layout"):   # carried by events / relations
        return []
    return [(_short(G, n), r, str(v), "") for r, v in d.get("attrs", []) if v is not None]


def _fmt(tr):
    s, r, o, t = tr
    return f"({s}, {r}, {o}" + (f", {t})" if t else ")")


def link_anchors(G, q, eligible, embed_linker=None, question_raw=None):
    anchors = set()
    for nid, pats in LEXICON.items():
        if nid in G and G.nodes[nid]["ntype"] in eligible and _any(pats, q):
            anchors.add(nid)
    if "Knowledge" in eligible and _any(KNOWLEDGE_CUES, q):
        anchors |= {n for n, d in G.nodes(data=True) if d["ntype"] == "Knowledge"}
    cues = question_cues(q)
    kinds = {k for k, pats in KIND_CUES.items() if _any(pats, q)}
    agents = agent_classes(cues)
    if "Track" in eligible and cues:
        anchors |= {n for n, d in G.nodes(data=True) if d["ntype"] == "Track" and d["cls"] in agents}
    if "Event" in eligible and kinds:
        anchors |= {n for n, d in G.nodes(data=True) if d["ntype"] == "Event" and d["kind"] in kinds
                    and G.nodes[d["agent"]]["cls"] in agents}
    if "Aggregate" in eligible and _any(COUNT_CUES, q):
        zones = {a.split(":", 1)[1] for a in anchors if a.startswith("zone:")}
        for n, d in G.nodes(data=True):
            if d["ntype"] != "Aggregate":
                continue
            if n.startswith("agg:max_in:") and (n.split(":")[-1] in zones or not zones):
                anchors.add(n)
            if n.startswith("agg:count:") and n.split(":")[-1] in agents:
                anchors.add(n)
    if embed_linker is not None:
        anchors |= embed_linker.link(G, question_raw or q, eligible)
    return anchors, cues, kinds, agents


def _in_window(d, window):
    if window is None or d["ntype"] != "Event":
        return True
    lo, hi = window
    t0 = d["t"]
    t1 = d["t_end"] if d.get("t_end") is not None else t0
    return t1 >= lo - 1e-6 and t0 <= hi + 1e-6


def _agent_ok(G, n, agents):
    d = G.nodes[n]
    if d["ntype"] == "Track":
        return d["cls"] in agents
    if d["ntype"] == "Event":
        return G.nodes[d["agent"]]["cls"] in agents
    return True


def _negatives(G, eligible, kinds, cues, agents, zone_anchors, window, dur):
    """Closed-world negatives: a linked (event kind, zone) pair, or a named
    agent group, with nothing matching in the graph within the window."""
    neg = []
    lo, hi = window if window else (0.0, dur)
    specific = sorted(cues - {"vehicle"})
    who = " or ".join(specific) if specific else "vehicle"
    if "Track" in eligible:
        present = {d["cls"] for _, d in G.nodes(data=True) if d["ntype"] == "Track"}
        for c in specific:
            if not (CUES[c][1] & present):
                neg.append((f"any moving {c}", "detected_in_clip", "-", f"t=0-{dur:g}s; none observed"))
    if "Event" in eligible and kinds:
        zones = [z.split(":", 1)[1] for z in zone_anchors] or [None]
        for k in sorted(kinds):
            for z in zones:
                hit = any(d["ntype"] == "Event" and d["kind"] == k and _in_window(d, (lo, hi))
                          and G.nodes[d["agent"]]["cls"] in agents
                          and (z is None or any(v == f"zone:{z}" for _, v in G.out_edges(n)))
                          for n, d in G.nodes(data=True))
                if not hit:
                    neg.append((f"any {who}", k, z or "-", f"t={lo:g}-{hi:g}s; none observed"))
    return neg


def _relation_triples(G, nodes, window):
    out = []
    for u in nodes:
        for _, v, k, d in G.out_edges(u, keys=True, data=True):
            if k not in RELATION_EDGES or v not in nodes:
                continue
            if "t" in d:
                if window and (d.get("t_end", d["t"]) < window[0] or d["t"] > window[1]):
                    continue
                t = _tstr(d["t"], d.get("t_end"))
                if d.get("lane"):
                    t += f"; lane={d['lane']}"
            else:
                t = ""
            out.append((_short(G, u), k, _short(G, v), t))
    return out


def retrieve(G, question, route=None, k_hop=C.K_HOP, top_k=C.TOP_K_TRIPLES,
             use_typing=True, use_temporal=True, use_traversal=True, use_relations=True,
             embed_linker=None):
    q = question.lower()
    dur = G.nodes["clip"].get("duration", 10.0) if "clip" in G else 10.0
    eligible = set(C.ROUTE_SCHEMA.get(route, C.ALL_NODE_TYPES) if (use_typing and route) else C.ALL_NODE_TYPES)
    window = parse_time_window(q, dur) if use_temporal else None
    # The dynamic part of the graph is in play only if the question links to it:
    # an agent, an event kind, a count, an ordering or a time expression.
    dynamic = bool(question_cues(q) or any(_any(p, q) for p in KIND_CUES.values())
                   or _any(COUNT_CUES, q) or _any(ORDER_CUES, q)
                   or parse_time_window(q, dur) is not None
                   or any(_any(LEXICON[a], q) for a in ("t:halfway", "t:end", "t:start")))
    if not dynamic:
        eligible -= DYNAMIC_TYPES
    out = Retrieval(window=window, route=route, dynamic=dynamic)

    anchors, cues, kinds, agents = link_anchors(G, q, eligible, embed_linker, question)
    if dynamic and "Event" in eligible and not any(G.nodes[a]["ntype"] == "Event" for a in anchors) \
            and (kinds or _any(ORDER_CUES, q)):
        anchors |= {n for n, d in G.nodes(data=True) if d["ntype"] == "Event" and _agent_ok(G, n, agents)}
    out.anchors = sorted(anchors)
    zone_anchors = {a for a in anchors if a.startswith("zone:")}
    negatives = _negatives(G, eligible, kinds, cues, agents, zone_anchors, window, dur) if dynamic else []

    # ── traversal ───────────────────────────────────────────────────────────
    if not anchors:
        dist = {}
    elif use_traversal:
        dist = {a: 0 for a in anchors}
        dq = deque(anchors)
        while dq:
            u = dq.popleft()
            if dist[u] >= k_hop:
                continue
            for v in set(G.successors(u)) | set(G.predecessors(u)):
                if (v in dist or v == "clip" or G.nodes[v]["ntype"] not in eligible
                        or not _agent_ok(G, v, agents)):
                    continue
                dist[v] = dist[u] + 1
                dq.append(v)
    else:  # flat: every eligible node, no structure used
        dist = {n: 0 for n, d in G.nodes(data=True)
                if d["ntype"] in eligible and n != "clip" and _agent_ok(G, n, agents)}

    scored = []
    for n, h in dist.items():
        d = G.nodes[n]
        if use_temporal and not _in_window(d, window):
            continue
        if d["ntype"] == "TimeAnchor" and n not in anchors:
            continue   # only anchors the question names are worth stating
        s = 1.0 / (1 + h)
        if d["ntype"] == "Event":
            if d["kind"] in kinds:
                s += 0.5
            if any(v in zone_anchors for _, v in G.out_edges(n)):
                s += 0.5
        scored.append((s, d.get("t", 0.0), n))
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))

    triples, seen = [], set()
    for _, _, n in scored:
        for tr in _node_triples(G, n):
            if tr not in seen:
                seen.add(tr)
                triples.append(tr)
        if len(triples) >= top_k:
            break
    triples = triples[:top_k]
    kept = {n for _, _, n in scored}
    if use_traversal and use_relations:
        triples += _relation_triples(G, kept, window if use_temporal else None)[:C.TOP_K_RELATIONS]
    triples += negatives

    # chronological order reads better and helps ordering questions
    def tkey(tr):
        m = re.match(r"t=([\d.]+)", tr[3] or "")
        return (0 if m else 1, float(m[1]) if m else 0.0)
    triples.sort(key=tkey)
    out.triples = triples
    out.n_nodes = len(dist)
    if triples:
        hdr = "Scene graph evidence (subject, relation, object, time), extracted automatically from the video"
        if window:
            hdr += f"; question window {window[0]:g}-{window[1]:g}s of a {dur:g}s clip"
        else:
            hdr += f"; clip length {dur:g}s"
        out.text = hdr + ":\n" + "\n".join(_fmt(t) for t in triples)
    return out
