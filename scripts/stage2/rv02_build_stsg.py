"""
rv02 — build the STSG for every clip referenced by a question list.

Three phases (results/revision/stsg/):
  1. perception/<key>.json  pixel-motion tracks + whole-clip pixel measurements (CPU, ~5 s/clip)
     background/<key>.jpg   whole-clip median background (vehicles removed)
  2. camera/<set>.json      per-camera self-calibration from ALL cached clips of that camera:
                            road geometry -> zones, camera background -> stationary agents
  3. graphs/<key>.json      graph from perception + calibration (CPU, fast)
With --shard k/n only phase 1 runs; afterwards run once with --graphs_only (phases 2-3).
After changing config.py thresholds on the dev split, also just re-run --graphs_only.

Examples
  # dev split (Set_11): write results/revision/questions_dev.jsonl and build its graphs
  python scripts/stage2/rv02_build_stsg.py --split dev
  # morning test set (the 4,058 questions); CPU only, 4 shards in parallel:
  for k in 0 1 2 3; do nice -n 19 python scripts/stage2/rv02_build_stsg.py --shard $k/4 & done; wait
  nice -n 19 python scripts/stage2/rv02_build_stsg.py --graphs_only
  # held-out conditions (videos must be downloaded first):
  python scripts/stage2/rv02_build_stsg.py --split heldout_afternoon
"""

import argparse
import json
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

import rv_common as R
from stsg.graph import save_graph, graph_stats


def write_split(B, name):
    """Write results/revision/questions_<name>.jsonl for a non-test split (rv_common.SPLITS)."""
    if name == "test_morning":
        return R.default_test_csv(B)
    rows, dropped = R.load_annotations(B, R.SPLITS[name])
    path = R.out_dir(B) / f"questions_{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    clips = {(r["set"], r["video_file_path"]) for r in rows}
    print(f"{name}: {len(rows)} questions, {len(clips)} clips, sets={R.SPLITS[name]} -> {path}\n"
          f"  qtypes={dict(Counter(r['qtype'] for r in rows))}; dropped categories={dict(dropped)}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--questions", default=None, help="CSV/JSONL question list (default: morning test)")
    ap.add_argument("--split", choices=list(R.SPLITS), default=None,
                    help="build a named split from the annotations (writes questions_<split>.jsonl)")
    ap.add_argument("--tag", default="", help="cache sub-folder suffix for alternative settings")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit_clips", type=int, default=None)
    ap.add_argument("--graphs_only", action="store_true", help="rebuild graphs from cached perception only")
    args = ap.parse_args()

    B = R.base_dir(args.base_dir)
    qpath = write_split(B, args.split) if args.split else (
        Path(args.questions) if args.questions else R.default_test_csv(B))
    if not qpath.is_absolute() and not qpath.exists():
        qpath = B / qpath
    rows = R.load_questions(qpath)
    clips = list(dict.fromkeys((r["set"], r["video_file_path"], r.get("video_abs")) for r in rows))
    k, n = map(int, args.shard.split("/"))
    clips = clips[k::n][:args.limit_clips]
    pdir = R.out_dir(B, "stsg", "perception" + args.tag)
    gdir = R.out_dir(B, "stsg", "graphs" + args.tag)
    bdir = R.out_dir(B, "stsg", "background" + args.tag)
    print(f"{len(clips)} clips (shard {args.shard}) from {qpath.name}", flush=True)

    # ── phase 1: per-clip perception (skipped with --graphs_only) ──────────
    times, missing, failed = [], 0, 0
    if not args.graphs_only:
        from stsg.perception import perceive_clip
        for i, (set_name, vfp, vabs) in enumerate(clips):
            key = R.clip_key(set_name, vfp)
            ppath = pdir / f"{key}.json"
            if ppath.exists():
                continue
            try:
                vp = vabs if vabs and Path(vabs).exists() else R.find_video_path(B, set_name, vfp)
                if not vp:
                    missing += 1
                    print(f"  [{i}] video not found: {set_name}/{vfp}", flush=True)
                    continue
                t0 = time.time()
                rec = perceive_clip(vp, set_name=set_name, save_background=bdir / f"{key}.jpg")
                times.append(time.time() - t0)
                json.dump(rec, open(ppath, "w"))
            except Exception as e:
                failed += 1
                print(f"  [{i}] {key} perception FAILED: {e}", flush=True)
                traceback.print_exc()
            if (i + 1) % 25 == 0:
                print(f"  [{i+1}/{len(clips)}] perception {np.mean(times) if times else 0:.1f}s/clip", flush=True)
        if n > 1:
            print(f"shard {args.shard}: perception done ({len(times)} new, {missing} missing, {failed} failed). "
                  f"After ALL shards finish, run once with --graphs_only to calibrate cameras and build graphs.")
            return

    # ── phase 2: per-camera self-calibration from all cached clips of each camera ──
    cals = R.calibrate_cameras(B, {s for s, _, _ in clips}, tag=args.tag)

    # ── phase 3: graphs ─────────────────────────────────────────────────────
    stats = []
    for i, (set_name, vfp, _) in enumerate(clips):
        key = R.clip_key(set_name, vfp)
        ppath = pdir / f"{key}.json"
        if not ppath.exists():
            missing += 1
            continue
        try:
            G = R.build_graph_for(json.load(open(ppath)), cals.get(set_name), key)
            save_graph(G, gdir / f"{key}.json")
            stats.append(graph_stats(G))
        except Exception as e:
            failed += 1
            print(f"  [{i}] {key} graph FAILED: {e}", flush=True)
            traceback.print_exc()

    if stats:
        nt = Counter()
        rel = Counter()
        for s in stats:
            nt.update(s["node_types"])
            rel.update(s["relations"])
        summary = {
            "clips_built": len(stats), "missing_video": missing, "failed": failed,
            "mean_nodes": float(np.mean([s["nodes"] for s in stats])),
            "mean_edges": float(np.mean([s["edges"] for s in stats])),
            "mean_node_types": {k: v / len(stats) for k, v in nt.items()},
            "mean_relations": {k: v / len(stats) for k, v in rel.items()},
            "perception_seconds_per_clip": float(np.mean(times)) if times else None,
            "questions": str(qpath), "shard": args.shard,
        }
        sp = R.out_dir(B, "stsg") / f"build_summary{args.tag}_{qpath.stem}_shard{k}of{n}.json"
        json.dump(summary, open(sp, "w"), indent=1)
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
