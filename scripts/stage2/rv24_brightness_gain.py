"""
rv24 — H6 check (PLAN.md): does text context help more on dark clips than on bright ones?

H6 came from the evening split, so evening is reported but NOT used for the decision. The decision uses
the two splits that did not form it (test, afternoon). Pre-declared in PLAN.md (2026-11-07):

  For each split, clips are cut at the split's median brightness (scene:illumination in the STSG graph)
  into dark / bright halves. Statistic D = mean over the confirmation splits of
  (gain on dark clips) - (gain on bright clips), gain = judge-free acc(cond) - acc(none), paired rows.
  p from a permutation test that shuffles the dark/bright label across clips within each split.
  H6 is supported if D > 0 with p < .05 for BOTH scene-text conditions (v1_flat, selfcaption);
  the control (instruct, no scene information) should show no such effect.

CPU only:
  python scripts/stage2/rv24_brightness_gain.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import rv_common as R
from rv21_judge_free import judge_free
from stsg.graph import load_graph

SPLITS = {  # name -> (run-file stem, used for the H6 decision)
    "test": ("overall_judged", True),
    "afternoon": ("questions_eval_afternoon", True),
    "evening": ("questions_eval_evening_a6000", False),
}
CONDS = ["v1_flat", "selfcaption", "instruct"]
N_PERM = 5000


def brightness(B, keys):
    gdir = B / "results" / "revision" / "stsg" / "graphs"
    out = {}
    for k in keys:
        p = gdir / f"{k}.json"
        if not p.exists():
            continue
        G = load_graph(p)
        if "scene:illumination" in G:
            att = dict((a, v) for a, v in G.nodes["scene:illumination"]["attrs"])
            out[k] = float(att["mean_brightness_0_255"])
    return out


def paired(B, backbone, cond, stem):
    d = B / "results" / "revision" / "runs" / backbone
    fb, fc = d / f"none__{stem}.csv", d / f"{cond}__{stem}.csv"
    if not (fb.exists() and fc.exists()):
        return None
    rd = lambda f: judge_free(pd.read_csv(f, dtype={"question_id": str}).fillna(""))
    m = rd(fc).merge(rd(fb)[["question_id", "set", "jf"]], on=["question_id", "set"], suffixes=("", "_b"))
    m["ck"] = [R.clip_key(s, v) for s, v in zip(m.set, m.video_file_path)]
    m["d"] = m.jf - m.jf_b
    return m[["ck", "qtype", "d"]]


def dark_minus_bright(df, dark_clips):
    dk = df.ck.isin(dark_clips)
    return df.d[dk].mean() - df.d[~dk].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--backbone", default="qwen3b_ft")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    rng = np.random.default_rng(args.seed)

    print("== brightness per split (clip mean V, 0-255) ==")
    data, bright = {}, {}
    for sp, (stem, _) in SPLITS.items():
        for c in CONDS:
            m = paired(B, args.backbone, c, stem)
            if m is not None:
                data[(sp, c)] = m
        clips = sorted({k for (s, _), m in data.items() if s == sp for k in m.ck})
        bright[sp] = brightness(B, clips)
        v = np.array(list(bright[sp].values()))
        if len(v):
            print(f"{sp:10s} clips {len(v):3d} (of {len(clips)})  min {v.min():5.1f}  median {np.median(v):5.1f}  "
                  f"max {v.max():5.1f}  below the graph's daylight threshold (140): {(v < 140).sum()}")

    rows, verdict = [], {}
    for c in CONDS:
        obs, perms = [], []
        for sp, (stem, confirm) in SPLITS.items():
            m = data.get((sp, c))
            if m is None:
                continue
            m = m[m.ck.isin(bright[sp])]
            clips = np.array(sorted(m.ck.unique()))
            b = np.array([bright[sp][k] for k in clips])
            dark = set(clips[b < np.median(b)])
            dk = m.ck.isin(dark)
            rows.append({"cond": c, "split": sp, "decides": confirm,
                         "n_dark": int(dk.sum()), "gain_dark": round(100 * m.d[dk].mean(), 1),
                         "n_bright": int((~dk).sum()), "gain_bright": round(100 * m.d[~dk].mean(), 1),
                         "dark_minus_bright": round(100 * dark_minus_bright(m, dark), 1)})
            if confirm:
                obs.append(dark_minus_bright(m, dark))
                ps = []
                for _ in range(N_PERM):
                    ps.append(dark_minus_bright(m, set(rng.permutation(clips)[:len(dark)])))
                perms.append(ps)
        if obs:
            D = float(np.mean(obs))
            P = np.mean(np.array(perms), axis=0)
            p = float((np.sum(P >= D) + 1) / (N_PERM + 1))
            verdict[c] = (round(100 * D, 1), round(p, 4), len(obs))

    pd.set_option("display.width", 200)
    print("\n== gain (pp, judge-free, cond - none) on dark vs bright halves ==")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n== H6 decision (test + afternoon only; one-sided permutation p, clips shuffled within split) ==")
    for c, (D, p, n) in verdict.items():
        print(f"{c:12s} D = {D:+5.1f} pp over {n} split(s)  p = {p}")
    ok = all(c in verdict and verdict[c][0] > 0 and verdict[c][1] < .05 for c in ("v1_flat", "selfcaption"))
    print("H6", "SUPPORTED" if ok else "NOT SUPPORTED", "(both scene-text conditions D > 0, p < .05)")
    out = B / "results" / "revision" / "analysis" / f"{args.backbone}__h6_brightness.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
