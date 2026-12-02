"""
Closed-form (yes/no) questions: answer polarity and graph-derived answers.

Used twice:
  * judge-free metric (scripts/stage2/rv21_judge_free.py): a prediction is correct iff its
    polarity equals the ground truth's. Rows where either polarity is undetermined
    are excluded, and coverage is reported alongside the score.
  * intrinsic graph check (scripts/stage2/rv03_graph_check.py): answer templated questions
    directly from the STSG and compare with the ground-truth polarity.
"""

import re

from .retrieve import parse_time_window, question_cues, agent_classes, LEXICON, _any

YESNO_START = re.compile(
    r"^\s*(is|are|was|were|does|do|did|can|could|has|have|had|will|would|should|"
    r"is it (?:true|correct|accurate)|true or false|accurate|correct|right)\b")
EXPLICIT_POS = re.compile(r"^\W*(yes|true|correct|indeed|affirmative|that is right)\b")
EXPLICIT_NEG = re.compile(r"^\W*(no|false|incorrect|nope|not really|wrong)\b")
NEG_CUES = re.compile(
    r"\b(not|never|none|nobody|nothing|neither|nor|cannot|without|absent|empty|"
    r"no (?:vehicle|car|one|bus|truck|pedestrian|train|motorcycle|such|signs?)|"
    r"does(?:n't| not) (?:occur|happen)|is(?:n't| not) observed|fails? to)\b|n't\b")
NEGATIVE_QUESTION = re.compile(r"\b(not|never|clear of|free of|without|absent|no |rather than)\b|n't\b")
WH_WORD = re.compile(r"\b(what|which|where|who|whom|how|why|when)\b")
# Words too generic to show that an answer affirms the question's predicate
GENERIC = set("""a an the is are was were does do did can could has have had will would should it this that
there any some one two three four five of in on at to by for from with into during before after until
clip video scene shot camera frame view vehicle vehicles car cars seconds second last first time
see visible appear appears seem seems true correct accurate right show shows exactly""".split())


# "Is it daytime or nighttime?" offers alternatives; the answer names one, it is not a yes/no.
ALTERNATIVES = re.compile(r"\b\w+(?:\s+\w+)?\s+or\s+(?!false\b)\w+")


def is_closed_form(question):
    q = question.lower()
    return (bool(YESNO_START.match(q)) and not WH_WORD.search(q)
            and not ALTERNATIVES.search(q.replace("true or false", "")))


def _predicate_stems(question):
    return {w[:5] for w in re.findall(r"[a-z]+", question.lower()) if len(w) >= 4 and w not in GENERIC}


def polarity(answer, question=None):
    """+1 (yes), -1 (no) or None (undetermined) for an answer to a yes/no question.

    Explicit yes/no/true/false wins. Otherwise a negation cue means no; a
    statement without negation counts as yes only if it repeats one of the
    question's predicate words ("A vehicle reaches the foreground" for "Does a
    vehicle reach the foreground?"). Answers that assert a contrasting attribute
    ("The surface looks dry" for "Is it wet?") stay undetermined, as does any
    implicit answer to a negatively phrased question."""
    a = str(answer).strip().lower()
    if not a or a.startswith("error"):
        return None
    if EXPLICIT_POS.match(a):
        return 1
    if EXPLICIT_NEG.match(a):
        return -1
    if question is not None and NEGATIVE_QUESTION.search(question.lower()):
        return None
    if NEG_CUES.search(a):
        return -1
    if question is None:
        return 1
    a_stems = {w[:5] for w in re.findall(r"[a-z]+", a)}
    return 1 if _predicate_stems(question) & a_stems else None


# ── answering templated questions from the graph ───────────────────────────

def _events(G, kind, zone=None, window=None, agents=None):
    out = []
    for n, d in G.nodes(data=True):
        if d.get("ntype") != "Event" or d["kind"] != kind:
            continue
        if zone and d.get("zone") != zone:
            continue
        cls = G.nodes[d["agent"]]["cls"]
        if agents and cls not in agents:
            continue
        if window:
            t1 = d["t_end"] if d.get("t_end") is not None else d["t"]
            if t1 < window[0] or d["t"] > window[1]:
                continue
        out.append(d)
    return out


def _attr(G, node, rel):
    if node not in G:
        return None
    return next((v for r, v in G.nodes[node]["attrs"] if r == rel), None)


def graph_answer(G, question):
    """Return (+1/-1, template_name) when the graph can answer this closed-form
    question directly, else (None, None)."""
    q = question.lower()
    if not is_closed_form(q) or NEGATIVE_QUESTION.search(q):
        return None, None
    # v3: comparisons ("is entering equal to leaving", "more cars than buses") are not existential
    # yes/no questions; leave them to the counting facts.
    if G.graph.get("rules") == "v3" and re.search(
            r"\bequal|\bsame (?:as|number|amount)|\bmore\b[\w\s]{0,30}\bthan\b|\bfewer\b|\bless\b[\w\s]{0,30}\bthan\b", q):
        return None, None
    dur = G.nodes["clip"].get("duration", 10.0)
    window = parse_time_window(q, dur)
    agents = agent_classes(question_cues(q))

    m = re.search(r"exactly (\w+) (?:cars?|vehicles?)", q)
    if m and re.search(r"at once|simultaneous|same time", q):
        from .retrieve import NUM_WORDS
        n = NUM_WORDS.get(m[1], int(m[1]) if m[1].isdigit() else None)
        zone = "centre" if re.search(r"lane", q) else ("foreground" if _any(LEXICON["zone:foreground"], q) else None)
        val = _attr(G, f"agg:max_in:{zone}" if zone else "agg:count:vehicle",
                    "max_simultaneous_vehicles" if zone else "distinct_count")
        if n is not None and val is not None:
            return (1 if val == n else -1), "exact_count_at_once"
    if _any(LEXICON["scene:illumination"], q) and re.search(r"night|dark", q):
        v = _attr(G, "scene:illumination", "time_of_day")
        if v:
            return (-1 if v.startswith("daylight") else 1), "night"
    # "Is the sun visible?" asks about the sun, not about daytime ("No, only the sunset")
    if _any(LEXICON["scene:illumination"], q) and re.search(r"day|natural|sunlight|sunny", q):
        v = _attr(G, "scene:illumination", "time_of_day")
        if v:
            return (1 if v.startswith("daylight") else -1), "daylight"
    # toward the camera only: "a train that approaches the road / the intersection" names another target
    if re.search(r"approach", q) and not re.search(
            r"approach\w*\s+(?:the\s+)?(?:road|intersection|junction|crossing|crosswalk|tracks?|signal|light|stop)", q):
        return (1 if _events(G, "approaches_camera", window=window, agents=agents) else -1), "approach"
    # existential only: not "have all cars entered", "do cars only enter"
    if (re.search(r"\breach|\benter|\barriv|get ?to", q) and _any(LEXICON["zone:foreground"], q)
            and not re.search(r"\ball\b|\bonly\b|\bevery\b", q)):
        return (1 if _events(G, "enters", zone="foreground", window=window, agents=agents) else -1), "reach_foreground"
    # existential stopping only: "does any vehicle stop", "is traffic stopped" — not "bus stop",
    # "all cars remain stationary", "stopped at the stop line", "stop for a pedestrian / the cyclist"
    if (re.search(r"\b(any|a|the|traffic)\b[\w\s]{0,20}\b(stop|stops|stopped|halts?|halted)\b", q)
            and not re.search(r"bus stop|stop line|stop sign|\ball\b|light|pedestrian|crosswalk|curb|stop\w* for\b", q)):
        return (1 if _events(G, "stops", window=window, agents=agents) else -1), "stops"
    return None, None
