"""
Answer-first context (PLAN.md Phase 2, candidate 3d; condition `stsg_af` in rv10). v3 graphs.

Motivation (1d): short, correct, clip-specific statements help the VLM; ~20 raw triples bury the one that
matters, ignore the question's time window in the wording, and never state counts. So the context opens
with 1-4 plain sentences derived from the graph for what the question asks about, then at most
AF_SUPPORT supporting triples from the normal retrieval:

  events      for each event kind the question names (stop / approach / enter a zone / leave / appear /
              move away), restricted to the named agents and the time window:
              "No vehicle approaches the camera between 5 and 10 s."  /
              "2 vehicles enter the foreground between 0 and 10 s (vehicle at 2.1 s, large vehicle at 7.3 s)."
  presence    when the question names an agent ("any pedestrians?"): how many detected, or none (hedged
              for people: the detector misses small / distant ones)
  parked      when the question is about stopping / waiting / parking: how many tracks never move
              (worded "parked, or waiting in a queue": motion alone cannot tell them apart)
  counts      on count cues: distinct moving and parked agents seen in the window; with a zone and
              "at once": the most vehicles at once in that zone
  order       on order cues with a zone: the order of vehicle arrival into that zone
  lighting    on illumination cues: daylight vs dark

The sentences state facts, never "the answer is yes". No context at all unless there is a summary sentence
or a linked static entity: questions about turns, signals, signs, planes ... are not in the graph.
"""

import re

from . import config as C
from .retrieve import (LEXICON, KIND_CUES, COUNT_CUES, ORDER_CUES, CUES, _any, agent_classes, question_cues,
                       parse_time_window, retrieve, _fmt)

AF_SUPPORT = 6
CLS_WORD = {"vehicle": "vehicle", "large_vehicle": "large vehicle (bus/truck/train)",
            "person_or_cyclist": "person or cyclist"}
CLS_SHORT = {"vehicle": "vehicle", "large_vehicle": "large vehicle", "person_or_cyclist": "person/cyclist"}
VERB = {"approaches_camera": "approach the camera", "moves_away": "move away from the camera",
        "stops": "stop (slow to a halt while moving in traffic)", "exits_view": "leave the view",
        "appears": "appear", "enters": "enter the {zone}"}
VERB_3SG = {"approaches_camera": "approaches the camera", "moves_away": "moves away from the camera",
            "stops": "stops (slows to a halt while moving in traffic)", "exits_view": "leaves the view",
            "appears": "appears", "enters": "enters the {zone}"}
DEPTH = ("foreground", "midground", "background")
STATIC_TYPES = {"StaticEntity", "Layout", "Knowledge", "SceneCondition"}


def _who(cues):
    specific = sorted(cues - {"vehicle"})
    if not specific:
        return "vehicle", "vehicles"
    if specific == ["person or cyclist"]:
        return "person or cyclist", "people or cyclists"
    if specific == ["large vehicle (bus/truck/train)"]:
        return "large vehicle (bus/truck/train)", "large vehicles (bus/truck/train)"
    return " or ".join(specific), " or ".join(specific) + " agents"


def _win(window, dur):
    lo, hi = window if window else (0.0, dur)
    return f"between {lo:g} and {hi:g} s" + ("" if window else " (whole clip)")


def _tracks(G, agents, window, parked=None):
    out = []
    for n, d in G.nodes(data=True):
        if d.get("ntype") != "Track" or d["cls"] not in agents:
            continue
        if parked is not None and bool(d.get("parked")) != parked:
            continue
        a = dict(d["attrs"])
        if window and (a["last_seen_s"] < window[0] or a["first_seen_s"] > window[1]):
            continue
        out.append(n)
    return out


def _events(G, kind, agents, window, zone=None):
    evs = []
    for n, d in G.nodes(data=True):
        if d.get("ntype") != "Event" or d["kind"] != kind:
            continue
        if G.nodes[d["agent"]]["cls"] not in agents:
            continue
        if zone and d.get("zone") != zone:
            continue
        if window:
            t1 = d["t_end"] if d.get("t_end") is not None else d["t"]
            if t1 < window[0] - 1e-6 or d["t"] > window[1] + 1e-6:
                continue
        evs.append(d)
    first = {}
    for d in sorted(evs, key=lambda d: d["t"]):
        first.setdefault(d["agent"], d)          # one mention per agent: its first matching event
    return sorted(first.values(), key=lambda d: d["t"])


def _when(d):
    te = d.get("t_end")
    return f"at {d['t']:g} s" if te is None or te - d["t"] < 0.5 else f"{d['t']:g}-{te:g} s"


def _zones_named(q):
    return [z for z in DEPTH if _any(LEXICON[f"zone:{z}"], q)]


def summarize(G, question):
    """Plain-sentence facts for the question, answer-first. Returns a list of sentences."""
    q = question.lower()
    dur = G.nodes["clip"].get("duration", 10.0) if "clip" in G else 10.0
    window = parse_time_window(q, dur)
    cues = question_cues(q)
    agents = agent_classes(cues)
    one, many = _who(cues)
    kinds = {k for k, pats in KIND_CUES.items() if _any(pats, q)}
    zones = _zones_named(q)
    when = _win(window, dur)
    out = []

    # events
    for k in sorted(kinds):
        targets = zones if k in ("enters", "appears") and zones else [None]
        if k == "enters" and not zones:
            continue                              # "enter the intersection": no such zone in the graph
        if k == "stops" and not re.search(r"\bstop|\bhalt|standstill|\bwait", q):
            continue                              # "parked" / "stationary" alone: the parked sentence covers it
        for z in targets:
            evs = _events(G, k, agents, window, zone=z if k == "enters" else None)
            v1, vn = VERB_3SG[k].format(zone=z), VERB[k].format(zone=z)
            if not evs:
                out.append(f"No {one} {v1} {when}.")
            else:
                items = ", ".join(f"{CLS_SHORT[G.nodes[d['agent']]['cls']]} {_when(d)}" for d in evs[:4])
                more = f", +{len(evs) - 4} more" if len(evs) > 4 else ""
                subj = f"1 {one}" if len(evs) == 1 else f"{len(evs)} {many}"
                out.append(f"{subj} {v1 if len(evs) == 1 else vn} {when} ({items}{more}).")
    # parked / standing agents (v3 graphs only carry the flag)
    if "stops" in kinds or re.search(r"\bpark|stationary|standing|not moving", q):
        n_p = len(_tracks(G, agents, window, parked=True))
        if n_p:
            out.append(f"{n_p} {one if n_p == 1 else many} {'stands' if n_p == 1 else 'stand'} still the whole time "
                       f"{'it is' if n_p == 1 else 'they are'} visible (parked, or waiting in a queue).")
    # presence of the named agents ("are there any pedestrians", "is a bus visible")
    # Existence only: "is a bus visible", "any pedestrians in the video?" -- not "did any car make a U turn"
    if cues and not kinds and not _any(COUNT_CUES, q) and (
            re.search(r"present|visible|\bsee\b|\bseen\b|there (?:is|are|was|were)|\bappear|\bspot|\bdetect", q)
            or re.search(r"\bany\b[\w\s]{0,15}?\b(?:pedestrians?|people|persons?|cyclists?|bikes?|bicycles?|"
                         r"bus(?:es)?|trucks?|trains?|motorcycles?|cars?|vehicles?)\s*(?:in\b|on\b|at\b|\?|$)", q)):
        tr = _tracks(G, agents, window)
        if tr:
            a = [dict(G.nodes[n]["attrs"]) for n in tr]
            t0 = min(x["first_seen_s"] for x in a)
            out.append(f"{len(tr)} {one if len(tr) == 1 else many} detected {when} (first seen at {t0:g} s).")
        elif agents <= {"person_or_cyclist"}:
            out.append(f"The detector found no {one} {when} (small or distant people can be missed).")
        else:
            out.append(f"No {one} detected {when}.")
    # counts
    if _any(COUNT_CUES, q):
        if zones and re.search(r"at once|simultaneous|same time|at the same|occup", q):
            for z in zones:
                n = f"agg:max_in:{z}"
                if n in G:
                    a = dict(G.nodes[n]["attrs"])
                    t = a.get("first_reached_at_s")
                    out.append(f"Most vehicles at once in the {z}: {a['max_simultaneous_vehicles']}"
                               + (f" (first at {t:g} s)." if t is not None else "."))
        else:
            moving = _tracks(G, agents, window, parked=False)
            parked = _tracks(G, agents, window, parked=True)
            s = f"Distinct {many} tracked {when}: {len(moving)} moving"
            out.append(s + (f" and {len(parked)} standing still (parked or queued)." if parked else "."))
    # order of arrival into a zone
    if zones and _any(ORDER_CUES, q):
        for z in zones:
            evs = sorted((d for _, d in G.nodes(data=True)
                          if d.get("ntype") == "Event" and d["kind"] == "enters" and d.get("zone") == z
                          and d.get("vehicle_order")), key=lambda d: d["vehicle_order"])
            if window:
                evs = [d for d in evs if window[0] - 1e-6 <= d["t"] <= window[1] + 1e-6]
            if evs:
                seq = ", ".join(f"{CLS_SHORT[G.nodes[d['agent']]['cls']]} ({d['t']:g} s)" for d in evs[:5])
                out.append(f"Order of vehicles entering the {z}: {seq}.")
    # lighting
    if _any(LEXICON["scene:illumination"], q) and "scene:illumination" in G:
        v = dict(G.nodes["scene:illumination"]["attrs"]).get("time_of_day")
        if v:
            out.append(f"Lighting: {v}.")
    return out


def answer_first(G, question):
    """(context text or None, number of items). Summary sentences first, then <= AF_SUPPORT triples."""
    dur = G.nodes["clip"].get("duration", 10.0) if "clip" in G else 10.0
    sents = summarize(G, question)
    res = retrieve(G, question, top_k=AF_SUPPORT)
    # Speak only when the graph represents what is asked: a summary sentence, or a linked static entity
    # (building, marking, vegetation, lighting, knowledge). Otherwise no context (1c: off-schema = noise).
    # A question about agents (pedestrians' T-shirts, a car's U turn) with nothing to say about them gets
    # no context, even if a generic word ("colour") links the building.
    static = any(G.nodes[a]["ntype"] in STATIC_TYPES for a in res.anchors if a in G)
    if not sents and (not static or question_cues(question.lower())):
        return None, 0
    # negatives are said in plain words by the summary (hedged for people); "near" is too vague to help
    support = [t for t in res.triples if "none observed" not in (t[3] or "") and t[1] != "near"][:AF_SUPPORT]
    if not sents and not support:
        return None, 0
    lines = [f"Facts about this {dur:g} s video, extracted automatically from the video:"]
    lines += [f"- {s}" for s in sents]
    if support:
        lines.append("Supporting detail (subject, relation, object, time):")
        lines += [_fmt(t) for t in support]
    return "\n".join(lines), len(sents) + len(support)
