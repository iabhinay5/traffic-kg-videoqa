"""
Domain-knowledge layer: road-marking classes from the MUTCD (knowledge/mutcd_markings.json).

The classes are general (every marking class in the cited MUTCD sections), and
are grounded per clip: a class is attached only if the pixel classifier's
detected marking shape maps to it. One shape -> one class gives
road_marking -instance_of-> kb:<class>; one shape -> several gives
road_marking -candidate_instance_of-> kb:<class> for each.
"""

import json
from functools import lru_cache
from pathlib import Path

KB_PATH = Path(__file__).resolve().parent / "knowledge" / "mutcd_markings.json"
KB_FIELDS = ("mutcd_section", "meaning", "driver_rule", "typical_location", "accompanying_sign")


@lru_cache(maxsize=1)
def load_kb(path=KB_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def attach_marking_knowledge(G, add_node):
    """Link G's road_marking node to the MUTCD classes its shape maps to."""
    if "road_marking" not in G:
        return
    kb = load_kb()
    shape = next((v for r, v in G.nodes["road_marking"]["attrs"] if r == "marking_type"), None)
    classes = kb["shape_to_classes"].get(shape, [])
    rel = "instance_of" if len(classes) == 1 else "candidate_instance_of"
    for cid in classes:
        c = kb["classes"][cid]
        nid = f"kb:{cid}"
        if nid not in G:
            add_node(G, nid, "Knowledge", f"{c['name']}: {c['meaning']}",
                     attrs=[[k, c[k]] for k in KB_FIELDS if c.get(k)])
        G.add_edge("road_marking", nid, key=rel)
