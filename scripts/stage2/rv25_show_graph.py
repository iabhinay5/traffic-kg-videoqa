"""
rv25 — print one clip's STSG in readable form (nodes by type, edges by relation, and what retrieval
sends to the VLM for a few questions). For explaining the graph; CPU only.
Use a dev clip, never one in the fact audit.

  python scripts/stage2/rv25_show_graph.py --clip Set_11__clip_003 > stsg_example.txt
"""

import argparse
from collections import defaultdict

import rv_common as R
from stsg.graph import load_graph
from stsg.retrieve import retrieve

QUESTIONS = ["Does any vehicle stop during the clip?",
             "How many vehicles reach the foreground?",
             "What colour is the building facade?",
             "Does a vehicle approach the camera after the halfway point?"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--clip", default="Set_11__clip_003")
    ap.add_argument("--max_per_type", type=int, default=8)
    args = ap.parse_args()
    B = R.base_dir(args.base_dir)
    G = load_graph(B / "results" / "revision" / "stsg" / "graphs" / f"{args.clip}.json")

    print(f"# STSG for {args.clip}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges\n")
    by_type = defaultdict(list)
    for n, d in G.nodes(data=True):
        by_type[d.get("ntype", "?")].append(n)
    print("## Nodes by type")
    for t, ns in sorted(by_type.items()):
        print(f"\n[{t}] ({len(ns)})")
        for n in ns[:args.max_per_type]:
            d = G.nodes[n]
            extra = {k: d[k] for k in ("kind", "t", "t_end", "cls") if k in d}
            attrs = "; ".join(f"{a}={v}" for a, v in d.get("attrs", []))
            print(f"  {n:28s} {d.get('label', '')[:50]:50s} {extra if extra else ''} {attrs}")
        if len(ns) > args.max_per_type:
            print(f"  ... {len(ns) - args.max_per_type} more")

    print("\n## Edges by relation (examples)")
    by_rel = defaultdict(list)
    for u, v, k, d in G.edges(keys=True, data=True):
        by_rel[k].append((u, v, {x: d[x] for x in ("t", "t_end") if x in d}))
    for k, es in sorted(by_rel.items(), key=lambda x: -len(x[1])):
        print(f"\n{k} ({len(es)})")
        for u, v, d in es[:4]:
            print(f"  {u} --{k}--> {v} {d if d else ''}")

    print("\n## What the VLM receives (retrieval per question)")
    for q in QUESTIONS:
        r = retrieve(G, q)
        print(f"\nQ: {q}\n{r.text if r.text else '(no context: nothing relevant in the graph)'}")


if __name__ == "__main__":
    main()
