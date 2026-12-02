"""
rv23 — inputs for experiment 1a (H4, oracle facts; design in PLAN.md).

From the fact-audit labels (results/revision/fact_audit/audit_<name>.csv, + audit_ADJ.csv if present)
writes
  results/revision/questions_audit.jsonl              every question on the audited clips
  results/revision/fact_audit/oracle_context.json     {clip_key: {audit_all, audit_verified, audit_human}}
rv10 then runs: --questions results/revision/questions_audit.jsonl
                --conditions none audit_all audit_verified audit_human

All three contexts share one header and one sentence format; only the facts differ.

  python scripts/stage2/rv23_oracle_prep.py
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import rv_common as R
from rv42_fact_audit import clip_facts
from stsg.graph import load_graph

HEADER = "Scene facts for this video:"
STATIC = {"facade_colour", "road_marking", "vegetation", "time_of_day"}


def _label(v):
    return int(v) if v in ("1", "0", "-1") else None


def gold_labels(od):
    """fact_id -> 1/0 from a single label, an agreed label, or audit_ADJ.csv; else absent."""
    votes, recall = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for f in sorted(od.glob("audit_*.csv")):
        if f.stem == "audit_ADJ":
            continue
        who = f.stem[len("audit_"):]
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["kind"] == "fact" and _label(r["value"]) in (0, 1):
                votes[r["fact_id"]][who] = _label(r["value"])
            elif r["kind"] == "recall" and r["value"] != "":
                recall[r["key"]][r["fact_type"]].append(float(r["value"]))
    adj = {}
    if (od / "audit_ADJ.csv").exists():
        adj = {r["fact_id"]: _label(r["value"]) for r in csv.DictReader(open(od / "audit_ADJ.csv", encoding="utf-8"))
               if r["kind"] == "fact" and _label(r["value"]) in (0, 1)}
    gold = {}
    for fid, v in votes.items():
        vals = set(v.values())
        if fid in adj:
            gold[fid] = adj[fid]
        elif len(vals) == 1:
            gold[fid] = vals.pop()
    return gold, recall


def sentence(text):
    s = re.sub(r"\s*\(track [^)]*\)", "", text).strip()
    return s if s.endswith(".") else s + "."


def human_sentences(rec):
    out = []
    n = rec.get("n_vehicles_reach_foreground")
    if n:
        k = round(sum(n) / len(n))
        out.append(f"{k} vehicle{'s' if k != 1 else ''} reach the foreground (the part of the road nearest the camera).")
    s = rec.get("any_vehicle_stops")
    if s:
        out.append("At least one vehicle stops during the clip." if sum(s) / len(s) >= 0.5
                   else "No vehicle stops during the clip.")
    m = rec.get("max_centre_lane")
    if m:
        out.append(f"At most {round(sum(m) / len(m))} vehicles are in the centre lane at the same time.")
    return out


def block(lines):
    return HEADER + "\n" + "\n".join(f"- {x}" for x in lines) if lines else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    od = B / "results" / "revision" / "fact_audit"
    gdir = B / "results" / "revision" / "stsg" / "graphs"
    keys = sorted(json.load(open(od / "assignment.json")))
    gold, recall = gold_labels(od)
    if not gold:
        raise SystemExit(f"no audit labels in {od} (audit_<name>.csv)")

    ctx, stats = {}, defaultdict(int)
    for k in keys:
        facts = [(f"{k}#{i}", t, s) for i, (t, s) in enumerate(clip_facts(load_graph(gdir / f"{k}.json")))]
        verified = [(t, s) for fid, t, s in facts if gold.get(fid) == 1]
        stats["facts"] += len(facts)
        stats["verified"] += len(verified)
        stats["wrong"] += sum(gold.get(fid) == 0 for fid, _, _ in facts)
        ctx[k] = {"audit_all": block([sentence(s) for _, _, s in facts]),
                  "audit_verified": block([sentence(s) for _, s in verified]),
                  "audit_human": block([sentence(s) for t, s in verified if t in STATIC]
                                       + human_sentences(recall.get(k, {})))}
    json.dump(ctx, open(od / "oracle_context.json", "w"), indent=1)

    rows = [r for r in R.load_questions(R.default_test_csv(B)) if R.clip_key(r["set"], r["video_file_path"]) in ctx]
    for sp in ("eval_afternoon", "eval_evening"):
        p = B / "results" / "revision" / f"questions_{sp}.jsonl"
        if p.exists():
            rows += [r for r in R.load_questions(p) if R.clip_key(r["set"], r["video_file_path"]) in ctx]
    keep = ["question_id", "video_file_path", "set", "qtype", "question", "actual_answer"]
    qout = B / "results" / "revision" / "questions_audit.jsonl"
    with open(qout, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({c: r.get(c, "") for c in keep}, ensure_ascii=False) + "\n")
    print(f"{len(keys)} clips: {stats['facts']} facts, {stats['verified']} verified correct, {stats['wrong']} wrong "
          f"(rest can't-tell / unresolved) -> {od/'oracle_context.json'}")
    print(f"{len(rows)} questions on audited clips -> {qout}")


if __name__ == "__main__":
    main()
