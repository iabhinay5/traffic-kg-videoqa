"""
Shared KG fact-retrieval and question-type routing logic.

Single source of truth for build_kg_prompt(), previously duplicated
(and drifted) between graphrag_eval_v3.py and ablation_study.py.

Two fixes relative to the original per-script copies, both verified against
results/sync_for_report/*.csv before being applied here:

1. Word-boundary matching instead of substring matching. Substring checks
   (`w in question.lower()`) fired the traffic_light trigger words "red" and
   "light" inside unrelated words: "occurred" (378 false hits across the
   4,058-question set, 0 true hits), "daylight"/"lighting" (404 false hits
   out of 459 substring hits for "light"). This spuriously injects "A traffic
   light/signal was detected in this scene" into ~34% of RR and ~44% of CI
   questions that have nothing to do with signals. It is not the cause of the
   -6.9pp ER regression (only 0.9% of ER questions were hit) but it is a real,
   free-to-fix bug.

2. Question-type routing via `route`. Restricts which fact categories are
   even eligible for injection, before the keyword match runs:
     - "Atr" -> only building colour + road marking (never YOLO fields).
       Targets the C(66.0%) -> D(39.0%) -27pp drop in the ablation.
     - "ER"  -> no facts at all. Targets the -6.9pp same-judge ER regression.
     - anything else (None, "BU", "RR", "CI") -> unrestricted, i.e. identical
       to the pre-router behaviour (any category may fire on keyword match).
       The ablation data shows no category-specific harm on BU/RR/CI, and
       RR's own KG-hit-rate is only 5.8%, so it is effectively already
       running as the no-KG baseline; restricting it further is not
       justified by evidence.

Also reconciled the two scripts' trigger-word lists (union of both, minus
the "sign" duplicate that existed in ablation_study.py's road_marking list
alongside the dedicated signs list — that duplication caused signs facts to
piggyback onto ~7/403 unrelated road-marking questions).
"""

import re

CATEGORY_TRIGGERS = {
    "building": [
        "colour", "color", "hue", "appear", "look", "shade",
        "building", "structure", "facade", "wall",
    ],
    "road_marking": [
        "marking", "painted", "road", "lane", "centre", "center",
        "middle", "shape",
    ],
    "vehicles": [
        "vehicle", "car", "bus", "truck", "motorcycle", "bicycle",
        "how many", "count", "type",
    ],
    "pedestrians": [
        "pedestrian", "person", "people", "walking", "crossing",
    ],
    "traffic_light": [
        "signal", "light", "traffic light", "green", "red", "amber",
    ],
    "signs": [
        "sign", "board", "signage",
    ],
}

NODE_FOR_CATEGORY = {
    "building": "building",
    "road_marking": "road_marking",
    "vehicles": "vehicles",
    "pedestrians": "pedestrians",
    "traffic_light": "traffic_light",
    "signs": "signs",
}

# route -> set of categories eligible for injection. Absent key (including
# None, "BU", "RR", "CI") means unrestricted — every category in
# CATEGORY_TRIGGERS is eligible, subject to the keyword match.
ROUTE_ALLOWED_CATEGORIES = {
    "Atr": {"building", "road_marking"},
    "ER": set(),
}

_TRIGGER_RE_CACHE = {}


def _compiled(word):
    if word not in _TRIGGER_RE_CACHE:
        _TRIGGER_RE_CACHE[word] = re.compile(r"\b" + re.escape(word) + r"\b")
    return _TRIGGER_RE_CACHE[word]


def _word_match(triggers, q_lower):
    return any(_compiled(w).search(q_lower) for w in triggers)


def _render_fact(category, n):
    if category == "building":
        return (f"The building color is {n['color']} "
                f"(color family: {n['color_family']}, measured from video frames).")
    if category == "road_marking":
        return f"The road marking is: {n['description']}."
    if category == "vehicles":
        return f"Vehicles detected: {n['type_counts']}. Most common: {n['most_common']}."
    if category == "pedestrians":
        return (f"Pedestrians: {'present' if n['present'] else 'none detected'} "
                f"(max count: {n['max_count']}).")
    if category == "traffic_light":
        return "A traffic light/signal was detected in this scene."
    if category == "signs":
        return f"Signs detected: {n['types']}."
    raise ValueError(f"unknown category: {category}")


def build_kg_prompt(G, question, route=None):
    """Return a KG context string, or None if no eligible facts matched.

    route: None (unrestricted / legacy behaviour), or one of the qtype
    labels "Atr" / "ER" / "BU" / "RR" / "CI". Only "Atr" and "ER" currently
    restrict the eligible category set (see ROUTE_ALLOWED_CATEGORIES);
    everything else is unrestricted.
    """
    nodes = dict(G.nodes(data=True))
    q_lower = question.lower()
    allowed = ROUTE_ALLOWED_CATEGORIES.get(route)  # None => unrestricted

    facts = []
    for category, triggers in CATEGORY_TRIGGERS.items():
        if allowed is not None and category not in allowed:
            continue
        node_key = NODE_FOR_CATEGORY[category]
        if node_key not in nodes:
            continue
        if not _word_match(triggers, q_lower):
            continue
        facts.append(_render_fact(category, nodes[node_key]))

    if not facts:
        return None
    return "Scene knowledge from video analysis:\n" + "\n".join(f"- {f}" for f in facts)


# ═══════════════════════ Question-type routing ═════════════════════════════
#
# Oracle routing uses the dataset's own qtype label directly — it is an upper
# bound, not a deployable system (UDVideoQA does not expose qtype at
# inference time). Predicted routing classifies from question text alone.
#
# Design note: only ER and Atr detection matter for behaviour, because those
# are the only two routes that restrict the category set (BU/RR/CI/"couldn't
# classify" all fall through to the same unrestricted treatment). The patterns
# below were built from a word-frequency contrast of question text against
# the oracle qtype label on the full 4,058-question set (see
# scripts/stage1/router_diagnostics.py) — NOT from downstream QA accuracy, per the
# "no tuning against the test set" rule. Measured on that same set:
#   ER:  precision 0.961, recall 0.698 (637 tp / 26 fp / 275 fn)
#   Atr: precision 0.975, recall 0.854 (344 tp /  9 fp /  59 fn)
# ER and RR turned out to share heavily overlapping vocabulary in this
# dataset (both are "which vehicle happened first" style templates); a
# higher-recall pattern set exists (~0.79 recall) but costs precision
# (~0.91, mostly new false positives on CI) — the conservative set below was
# kept as the reported "predicted" condition because CI's KG-hit-rate is high
# (42.5%) and its facts help (+3.6pp), so false positives there are more
# costly than the residual ER regression from lower recall.

_ER_PATTERNS = [
    r"before.*\bends?\b",
    r"last (?:three|two|\d+) seconds",
    r"\bapproach",
    r"immediate foreground",
    r"\bends\b",
    r"\breach(?:es)? the (?:near|immediate)",
]
_ATR_PATTERNS = [
    r"\bmarking\b",
    r"\bbuilding\b",
    r"\bstructure\b",
    r"\bcolou?r\b",
    r"\bpainted\b",
    r"\btall\b",
    r"\bprominent\b",
    r"\bright side\b",
]


def predicted_route(question):
    """Rule-based route prediction from question text only (no ground truth)."""
    q = question.lower()
    er_hits = sum(1 for p in _ER_PATTERNS if re.search(p, q))
    atr_hits = sum(1 for p in _ATR_PATTERNS if re.search(p, q))
    if atr_hits > 0 and atr_hits >= er_hits:
        return "Atr"
    if er_hits > 0:
        return "ER"
    return None


def oracle_route(qtype):
    """Route from the dataset's ground-truth qtype label. Upper bound only —
    not available at deployment; report alongside predicted_route(), never
    in place of it."""
    return qtype if qtype in ROUTE_ALLOWED_CATEGORIES else None
