"""
rv33 -- question-needs analysis: WHAT KIND OF FACTS do the dataset's questions ask about?
Input to the representation research (2026-11-12): which layers / fact types a video representation must
hold, ranked by how many questions need them, and which ones our current graph (v3 STSG) already covers.

Each question gets one or more NEED tags from keyword rules on the question text (multi-label). A second
signal from the answer text: does the answer name a colour / a vehicle type (questions like "which vehicle
..." need attributes even when the question does not say so).

Every NEED maps to a representation LAYER:
  static    camera-level, does not change in the clip (road, buildings, markings, weather, lighting)
  object    who is there and what they look like (presence, type, colour, count)
  spatial   where things are at a moment, alone or relative to each other
  temporal  what changes: motion, stops, turns, speed, order, timing
  context   traffic control (lights, signs, crossings) -- static objects whose state changes
  reasoning causal / hypothetical / normative: needs reasoning ON TOP of facts, not a fact itself
and to COVERED (the v3 graph holds it today), PARTIAL, or NO.

Outputs (results/revision/question_needs/):
  needs_<stem>.csv            one row per question: tags, layers, answer signals
  summary_<stem>.json / .md   share of questions per need and per layer, overall and per qtype;
                              coverage of the current graph; untagged share
  check_<stem>.csv            stratified random sample (seeded) for a MANUAL check of the tagger
                              (columns to fill: ok_tags, missing_tags)

  python scripts/stage2/rv33_question_needs.py --questions results/revision/questions_dev.jsonl
"""

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import rv_common as R

COLOURS = (r"white|black|grey|gray|silver|red|blue|green|yellow|orange|brown|beige|golden|gold|purple|pink|"
           r"maroon|dark[- ]coloured|light[- ]coloured|dark[- ]colored|light[- ]colored")
VTYPES = (r"cars?|sedans?|suvs?|vans?|minivans?|pick-?ups?|pickup trucks?|trucks?|lorr(?:y|ies)|buses|bus|"
          r"trains?|trams?|motorcycles?|motorbikes?|scooters?|bikes?|bicycles?|taxis?|cabs?|ambulances?|"
          r"police|jeeps?|trailers?|tankers?|vehicles?")
PEOPLE = r"pedestrians?|people|persons?|person|man|men|woman|women|walkers?|cyclists?|riders?|children|kids?"

# need -> (layer, current-graph coverage, patterns). Order = display order.
NEEDS = {
    # object layer
    "presence":       ("object", "covered", [r"\bis there\b", r"\bare there\b", r"\bwas there\b", r"\bwere there\b",
                                             r"\bpresent\b", r"\bvisible\b", r"\bappear", r"\bcan (?:you|we|one) see\b",
                                             r"\bseen\b", r"\bexist", r"\bspot",
                                             # "any pedestrians?", "any bus in the video" -- not "did any car turn"
                                             r"\bany\b[\w\s]{0,15}?\b(?:" + VTYPES + "|" + PEOPLE + r")\s*(?:in\b|on\b|at\b|\?|$)"]),
    "count":          ("object", "partial", [r"how many", r"number of", r"\bcount", r"\bexactly\b", r"\bmore than\b",
                                             r"\bfewer\b", r"\bless than\b", r"\bat least\b", r"\bmultiple\b", r"\bseveral\b",
                                             r"\b(?:one|two|three|four|five|six|single)\s+(?:" + VTYPES + "|" + PEOPLE + r")\b"]),
    "object_type":    ("object", "partial", [r"\b(?:sedans?|suvs?|vans?|minivans?|pick-?ups?|trucks?|lorr|buses|bus|trains?|"
                                             r"trams?|motorcycles?|motorbikes?|scooters?|bicycles?|taxis?|ambulances?|police|"
                                             r"jeeps?|trailers?|tankers?)\b", r"\btype of\b", r"\bkind of\b", r"\bwhat vehicle\b",
                                             r"\bwhich vehicle\b"]),
    "people":         ("object", "partial", [r"\b(?:" + PEOPLE + r")\b"]),
    "colour":         ("object", "no",      [r"\b(?:" + COLOURS + r")\b", r"\bcolou?r"]),
    "other_attribute":("object", "no",      [r"\bsize\b", r"\blarge\b", r"\bsmall\b", r"\bbig\b", r"\bshape\b", r"\bcarrying\b",
                                             r"\bload", r"\bheadlights?\b", r"\blights? on\b", r"\bindicator", r"\bblinker",
                                             r"\bhelmet", r"\bshirt", r"\bwearing\b", r"\bclothes|\bclothing", r"\bbag\b"]),
    # spatial layer
    "zone_position":  ("spatial", "covered", [r"\bforeground\b", r"\bbackground\b", r"\bmiddle\b", r"\bcent(?:re|er|ral)\b",
                                              r"\bleft side\b", r"\bright side\b", r"\bon the (?:left|right)\b", r"\btop of\b",
                                              r"\bbottom of\b", r"\b(?:near|close to|far from) the camera\b", r"\bin the distance\b",
                                              r"\bdistant\b", r"\bfar\b", r"\bedge of\b", r"\bcorner\b"]),
    "lane":           ("spatial", "partial", [r"\blanes?\b", r"\bshoulder\b", r"\bmedian\b", r"\bsidewalk\b", r"\bpavement\b",
                                              r"\bopposite (?:side|direction)\b", r"\bon the road\b", r"\bkerb|\bcurb"]),
    "relative_space": ("spatial", "partial", [r"\bin front of\b", r"\bbehind\b", r"\bnext to\b", r"\bbeside\b", r"\bbetween\b",
                                              r"\badjacent\b", r"\bahead of\b", r"\bcloser\b", r"\bnearer\b", r"\bfarther\b",
                                              r"\bfurther\b", r"\bnear (?:the|a|an) (?!camera)", r"\bfollowing\b", r"\bqueue\b",
                                              r"\bline of\b", r"\bside by side\b", r"\bparallel\b", r"\bgap\b", r"\bdistance between\b"]),
    # temporal layer
    "motion_direction":("temporal", "partial", [r"\bmov(?:e|es|ed|ing)\b", r"\bapproach", r"\btoward", r"\baway from\b",
                                               r"\bdirection\b", r"\bleft to right\b", r"\bright to left\b", r"\bheading\b",
                                               r"\btravel", r"\bdriv(?:e|es|ing|en)\b", r"\bpass(?:es|ed|ing)?\b", r"\bcross(?:es|ed|ing)?\b",
                                               r"\benter", r"\bexit", r"\bleav(?:e|es|ing)\b", r"\breach", r"\barriv", r"\bcome", r"\bgo(?:es|ing)?\b",
                                               r"\bflow\b"]),
    "turn_lane_change":("temporal", "no",     [r"\bturn", r"\bu[- ]?turn", r"\bstraight\b", r"\bchange(?:s|d)? lanes?\b",
                                               r"\blane change", r"\bmerg", r"\breverse", r"\bback(?:s|ed)? up\b", r"\bovertak",
                                               r"\bswerv", r"\bcut(?:s)? in"]),
    "stop_wait":      ("temporal", "covered", [r"\bstop", r"\bhalt", r"\bwait", r"\bparked\b", r"\bpark(?:s|ing)?\b",
                                               r"\bstationary\b", r"\bstand(?:s|ing)? still\b", r"\bstandstill\b", r"\bidle\b",
                                               r"\bremain", r"\bstay"]),
    "speed":          ("temporal", "no",      [r"\bspeed", r"\bfast", r"\bslow", r"\bquick", r"\baccelerat", r"\bdecelerat",
                                               r"\bbrak", r"\bsudden", r"\babrupt", r"\brush", r"\bhurr"]),
    "order_sequence": ("temporal", "partial", [r"\bfirst\b", r"\bsecond\b", r"\bthird\b", r"\blast\b", r"\bbefore\b", r"\bafter\b",
                                               r"\bthen\b", r"\bearlier\b", r"\blater\b", r"\border\b", r"\bsequence\b", r"\bprecede",
                                               r"\bfollow(?:s|ed)\b", r"\bnext\b", r"\bhappen(?:ed|s)? first\b", r"\bwhile\b",
                                               r"\bat the same time\b", r"\bsimultaneous", r"\bduring\b", r"\bwhen\b", r"\buntil\b"]),
    "time_window":    ("temporal", "covered", [r"\d+\s*(?:s|sec|secs|seconds?)\b", r"\b\d{1,2}:\d{2}\b", r"\bbeginning\b",
                                               r"\bstart of\b", r"\bend of\b", r"\bat the end\b", r"\bhalfway\b", r"\bmidway\b",
                                               r"\bthroughout\b", r"\bentire (?:video|clip)\b", r"\bwhole (?:video|clip)\b"]),
    # context: traffic control
    "traffic_light":  ("context", "no",      [r"traffic lights?", r"\bsignals?\b", r"\bred light\b", r"\bgreen light\b",
                                              r"\byellow light\b", r"\bamber\b", r"\blight (?:turns?|changes?|is)\b",
                                              r"\b(?:red|green|amber|yellow)\b[\w\s]{0,10}\blight\b",
                                              r"\blights?\b[\w\s]{0,15}\b(?:red|green|amber|yellow)\b"]),
    "signs_markings": ("context", "partial", [r"\bsigns?\b", r"\bmarkings?\b", r"\bpainted\b", r"\barrows?\b", r"\bzebra\b",
                                              r"\bcrosswalk", r"\bcrossing\b", r"\bstop line\b", r"\bkeep[- ]clear\b", r"\bbox\b",
                                              r"\bbarriers?\b", r"\bgates?\b", r"\bboom\b", r"\brailway\b", r"\brail(?:road)?\b",
                                              r"\btracks?\b(?! (?:of|the))", r"\bcones?\b", r"\bbollards?\b", r"\bpoles?\b"]),
    # static scene
    "static_scene":   ("static", "partial",  [r"\bbuildings?\b", r"\bfacade\b", r"\btrees?\b", r"\bpalm", r"\bplants?\b",
                                              r"\bvegetation\b", r"\bsky\b", r"\bclouds?\b", r"\bbridge\b", r"\bwall\b", r"\bfence\b",
                                              r"\bstreet ?lights?\b", r"\blamp", r"\bbillboard", r"\bshop", r"\bstructure\b"]),
    # where things are on the ROAD (intersection, which road, sidewalk): needs a road map, not image zones
    "road_layout":    ("static", "no",       [r"\bintersection\b", r"\bjunction\b", r"\broundabout\b", r"\broads?\b",
                                              r"\bstreets?\b", r"\bhighway\b", r"\bparking (?:lot|area|space)\b", r"\bentrance\b",
                                              r"\bexit ramp\b", r"\bslip road\b", r"\bdriveway\b"]),
    "scene_colour":   ("static", "covered", []),   # set in tag(): colour of the building / scenery, not of an agent
    "weather_light":  ("static", "partial",  [r"\bnight\b", r"\bday(?:time|light)?\b", r"\bdark", r"\bbright", r"\bsun",
                                              r"\bshadows?\b", r"\bglare\b", r"\blighting\b", r"\brain", r"\bwet\b", r"\bfog",
                                              r"\bweather\b", r"\bclear\b", r"\bovercast\b", r"\bsnow", r"\bdusk\b", r"\bdawn\b",
                                              r"\bmorning\b", r"\bevening\b", r"\bafternoon\b"]),
    "camera":         ("static", "no",       [r"\bcamera (?:angle|view|position|shake|mov)", r"\bzoom", r"\bfield of view\b",
                                              r"\bviewpoint\b", r"\bperspective\b", r"\bblur", r"\bfootage\b"]),
    # reasoning on top of facts
    "interaction":    ("reasoning", "no",    [r"\byield", r"\bgive way\b", r"\bblock", r"\bcollid", r"\bcollision\b", r"\bcrash",
                                              r"\baccident", r"\bnear[- ]miss", r"\bhit\b", r"\bavoid", r"\binteract", r"\bconflict",
                                              r"\bcut off\b", r"\bin the way\b", r"\bobstruct", r"\bcongest", r"\btraffic jam\b",
                                              r"\bbusy\b", r"\bheavy traffic\b", r"\blight traffic\b", r"\bdensity\b"]),
    "causal_why":     ("reasoning", "no",    [r"\bwhy\b", r"\bbecause\b", r"\breason\b", r"\bcause", r"\bdue to\b", r"\bpurpose\b",
                                              r"\bso that\b", r"\bin order to\b", r"\bexplain"]),
    "hypothetical":   ("reasoning", "no",    [r"\bif\b", r"\bwould\b", r"\bcould\b", r"\bwhat if\b", r"\bsuppose", r"\bimagine",
                                              r"\bhad\b.*\bwould\b", r"\bshould\b", r"\blikely\b", r"\bpredict", r"\bexpect", r"\bwill\b"]),
    "rule_legality":  ("reasoning", "no",    [r"\blegal", r"\billegal", r"\bviolat", r"\bobey", r"\bbreak(?:s|ing)? the\b",
                                              r"\brule", r"\blaw\b", r"\ballowed\b", r"\bpermitted\b", r"\bsafe", r"\bdanger",
                                              r"\brisk", r"\bright of way\b", r"\bjaywalk", r"\breckless"]),
}
LAYERS = ["object", "spatial", "temporal", "context", "static", "reasoning"]
COMPILED = {n: [re.compile(p) for p in pats] for n, (_, _, pats) in NEEDS.items()}
ANS_COLOUR = re.compile(r"\b(?:" + COLOURS + r")\b")
ANS_TYPE = re.compile(r"\b(?:sedans?|suvs?|vans?|pick-?ups?|trucks?|buses|bus|trains?|motorcycles?|motorbikes?|"
                      r"scooters?|bicycles?|taxis?|ambulances?|jeeps?)\b")
AGENT_WORD = re.compile(r"\b(?:" + VTYPES + "|" + PEOPLE + r")\b")
WHICH = re.compile(r"\b(?:which|what)\b[\w\s]{0,15}\b(?:" + VTYPES + "|" + PEOPLE + r"|one|object)\b")


def tag(q, a=""):
    ql, al = q.lower(), str(a).lower()
    tags = {n for n, ps in COMPILED.items() if any(p.search(ql) for p in ps)}
    # "red light", "the light had been red": a light state, not an object colour
    if "traffic_light" in tags and "colour" in tags:
        rest = re.sub(r"\b(?:red|green|amber|yellow)\b(?=[\w\s]{0,10}\b(?:lights?|signals?)\b)", "", ql)
        rest = re.sub(r"\b(?:lights?|signals?)\b[\w\s]{0,15}\b(?:red|green|amber|yellow)\b", "", rest)
        if not any(p.search(rest) for p in COMPILED["colour"]):
            tags.discard("colour")
    # "what colour is the building": scenery colour (the graph has it), unless an agent is named too
    if "colour" in tags and "static_scene" in tags and not AGENT_WORD.search(ql):
        tags.discard("colour")
        tags.add("scene_colour")
    # "which car ..." questions whose answer names a colour / type need those attributes
    if WHICH.search(ql):
        if ANS_COLOUR.search(al):
            tags.add("colour")
        if ANS_TYPE.search(al):
            tags.add("object_type")
    return tags


def pct(n, d):
    return round(100.0 * n / d, 1) if d else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--questions", default="results/revision/questions_dev.jsonl")
    ap.add_argument("--check_n", type=int, default=120, help="size of the manual-check sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    qpath = Path(args.questions)
    if not qpath.is_absolute() and not qpath.exists():
        qpath = B / qpath
    rows = R.load_questions(qpath)
    odir = R.out_dir(B, "question_needs")
    stem = qpath.stem

    recs = []
    for r in rows:
        t = tag(r["question"], r.get("actual_answer", ""))
        layers = sorted({NEEDS[n][0] for n in t}, key=LAYERS.index)
        cov = {NEEDS[n][1] for n in t}
        # how far the current graph gets: all needed facts covered / some / none / untagged
        if not t:
            status = "untagged"
        elif cov == {"covered"}:
            status = "covered"
        elif "covered" in cov or "partial" in cov:
            status = "partial"
        else:
            status = "not_covered"
        recs.append({"set": r["set"], "question_id": r["question_id"], "qtype": r["qtype"],
                     "question": r["question"], "answer": r.get("actual_answer", ""),
                     "needs": "|".join(sorted(t, key=list(NEEDS).index)), "layers": "|".join(layers),
                     "n_needs": len(t), "graph_coverage": status})
    with open(odir / f"needs_{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)

    N = len(recs)
    qtypes = sorted({r["qtype"] for r in recs})
    by_qt = defaultdict(list)
    for r in recs:
        by_qt[r["qtype"]].append(r)

    def share(rs, key, val):
        return pct(sum(val in r[key].split("|") for r in rs), len(rs))

    need_rows = []
    for n, (layer, cov, _) in NEEDS.items():
        need_rows.append({"need": n, "layer": layer, "graph": cov, "all": share(recs, "needs", n),
                          **{qt: share(by_qt[qt], "needs", n) for qt in qtypes}})
    need_rows.sort(key=lambda x: -x["all"])
    layer_rows = [{"layer": L, "all": share(recs, "layers", L), **{qt: share(by_qt[qt], "layers", L) for qt in qtypes}}
                  for L in LAYERS]
    status = Counter(r["graph_coverage"] for r in recs)
    status_qt = {qt: Counter(r["graph_coverage"] for r in by_qt[qt]) for qt in qtypes}
    combos = Counter(r["layers"] for r in recs if r["layers"]).most_common(10)
    summary = {"questions": str(qpath), "n": N, "per_qtype_n": {qt: len(by_qt[qt]) for qt in qtypes},
               "needs": need_rows, "layers": layer_rows,
               "graph_coverage": {k: pct(v, N) for k, v in status.items()},
               "graph_coverage_per_qtype": {qt: {k: pct(v, len(by_qt[qt])) for k, v in c.items()}
                                            for qt, c in status_qt.items()},
               "mean_needs_per_question": round(sum(r["n_needs"] for r in recs) / N, 2),
               "top_layer_combinations": combos}
    json.dump(summary, open(odir / f"summary_{stem}.json", "w"), indent=1)

    md = [f"# Question needs: {qpath.name} ({N} questions)", "",
          f"Mean needs per question: {summary['mean_needs_per_question']}. "
          f"Current graph: " + ", ".join(f"{k} {v}%" for k, v in sorted(summary['graph_coverage'].items())), "",
          "## Needs (% of questions)", "",
          "| need | layer | graph now | all | " + " | ".join(qtypes) + " |",
          "|---|---|---|---|" + "---|" * len(qtypes)]
    md += [f"| {x['need']} | {x['layer']} | {x['graph']} | {x['all']} | " + " | ".join(str(x[qt]) for qt in qtypes) + " |"
           for x in need_rows]
    md += ["", "## Layers (% of questions needing at least one fact of the layer)", "",
           "| layer | all | " + " | ".join(qtypes) + " |", "|---|---|" + "---|" * len(qtypes)]
    md += [f"| {x['layer']} | {x['all']} | " + " | ".join(str(x[qt]) for qt in qtypes) + " |" for x in layer_rows]
    md += ["", "## Most common layer combinations", ""] + [f"- {c or '(none)'}: {pct(n, N)}%" for c, n in combos]
    (odir / f"summary_{stem}.md").write_text("\n".join(md), encoding="utf-8")

    # stratified manual-check sample: equal per qtype, untagged ones included
    rnd = random.Random(args.seed)
    per = max(1, args.check_n // max(1, len(qtypes)))
    sample = [r for qt in qtypes for r in rnd.sample(by_qt[qt], min(per, len(by_qt[qt])))]
    with open(odir / f"check_{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["qtype", "question", "answer", "needs", "ok_tags", "missing_tags"])
        w.writeheader()
        for r in sample:
            w.writerow({"qtype": r["qtype"], "question": r["question"], "answer": r["answer"], "needs": r["needs"],
                        "ok_tags": "", "missing_tags": ""})

    print("\n".join(md))
    print(f"\nuntagged examples:")
    for r in [r for r in recs if not r["needs"]][:15]:
        print(f"  [{r['qtype']}] {r['question']}")
    print(f"\nwrote {odir}/needs_{stem}.csv, summary_{stem}.json/.md, check_{stem}.csv")


if __name__ == "__main__":
    main()
