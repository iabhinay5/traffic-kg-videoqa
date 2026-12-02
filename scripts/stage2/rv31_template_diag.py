"""
rv31 — why does a graph-check template fail? DEV ONLY, read-only.

For every dev question answered by a template (stops / reach_foreground / approach by default), prints the
ground truth, the answer from each graph version (v2 motion vs v3 detector), and for every WRONG v3 answer
the events that triggered "yes" with the agent's track summary: class, seen span, net and max displacement
of the box bottom-centre (normalised), and the fraction of its samples that are "slow" (speed < STOP_SPEED).
A parked car shows up as a long track with near-zero displacement and slow_frac ~1.

  python scripts/stage2/rv31_template_diag.py --tag_a "" --tag_b _det [--templates stops,reach_foreground]
"""

import argparse
import json
from collections import Counter

import numpy as np

import rv_common as R
from stsg import config as C
from stsg.closed_form import graph_answer, polarity, _events, parse_time_window, agent_classes, question_cues
from stsg.graph import load_graph

KIND = {"stops": ("stops", None), "reach_foreground": ("enters", "foreground"),
        "approach": ("approaches_camera", None)}


def track_summary(rec, raw_id):
    tr = rec["tracks"].get(str(raw_id)) or rec["tracks"].get(raw_id)
    if not tr:
        return "no perception track"
    obs = tr.get("obs") or []
    if len(obs) < 2:
        return f"{tr.get('cls')} ({len(obs)} obs)"
    a = np.asarray(obs, dtype=float)                                 # t, x1, y1, x2, y2, conf
    t, cx, by = a[:, 0], (a[:, 1] + a[:, 3]) / 2, a[:, 4]
    d = np.hypot(cx - cx[0], by - by[0])
    dt = np.diff(t)
    dt[dt <= 0] = 1e-3
    slow = (np.hypot(np.diff(cx), np.diff(by)) / dt) < C.STOP_SPEED
    return (f"{tr.get('cls')} t={t[0]:.1f}-{t[-1]:.1f}s net={d[-1]:.3f} max={d.max():.3f} "
            f"slow={slow.mean():.2f} by={by.min():.2f}-{by.max():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--tag_a", default="")
    ap.add_argument("--tag_b", default="_det")
    ap.add_argument("--templates", default="stops,reach_foreground,approach")
    args = ap.parse_args()
    want = set(args.templates.split(","))
    B = R.base_dir(args.base_dir)
    S = B / "results" / "revision" / "stsg"
    rows = R.load_questions(B / "results" / "revision" / "questions_dev.jsonl")
    cache, tally = {}, Counter()

    def G(tag, k):
        p = S / ("graphs" + tag) / f"{k}.json"
        if (tag, k) not in cache:
            cache[(tag, k)] = load_graph(p) if p.exists() else None
        return cache[(tag, k)]

    for r in rows:
        k = R.clip_key(r["set"], r["video_file_path"])
        ga, gb = G(args.tag_a, k), G(args.tag_b, k)
        if gb is None:
            continue
        b, tmpl = graph_answer(gb, r["question"])
        gt = polarity(r["actual_answer"], r["question"])
        if tmpl not in want or b is None or gt is None:
            continue
        a = graph_answer(ga, r["question"])[0] if ga is not None else None
        tally[(tmpl, "v2_ok" if a == gt else "v2_bad", "v3_ok" if b == gt else "v3_bad")] += 1
        if b == gt:
            continue
        print(f"\n[{tmpl}] {k} q{r['question_id']}: {r['question']}")
        print(f"   GT: {str(r['actual_answer'])[:90]}  | v2={a} v3={b}")
        if b == 1:
            kind, zone = KIND[tmpl]
            q = r["question"].lower()
            dur = gb.nodes["clip"].get("duration", 10.0)
            evs = _events(gb, kind, zone=zone, window=parse_time_window(q, dur),
                          agents=agent_classes(question_cues(q)))
            rec = json.load(open(S / ("perception" + args.tag_b) / f"{k}.json"))
            for e in evs[:6]:
                raw = e["agent"].split(":", 1)[1]
                print(f"   - {e.get('label', kind)} @{e['t']:.1f}s :: {track_summary(rec, raw)}")
            if len(evs) > 6:
                print(f"   ... {len(evs) - 6} more")
    print("\nsummary (template, v2, v3): n")
    for key, n in sorted(tally.items()):
        print("  ", key, n)


if __name__ == "__main__":
    main()
