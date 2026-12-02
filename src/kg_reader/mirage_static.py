"""
mirage_static -- side test (2026-11-23): can Mirage (Cactus Compute, 51M-parameter on-device VLM, Apache-2.0)
replace the server static-layer draft (rv35: Grounding DINO + Qwen2.5-VL-3B)?

Mirage looks at 512 px, so a 1920x1080 traffic frame loses small text and markings. We run it on the whole frame
AND on a 3x2 grid of overlapping tiles (each tile ~ 760x620 px), and pool objects / text / scene fields.
Run with the separate environment (does not touch the main Python):

  <separate venv with cactus>/python mirage_static.py            # all cameras with a reference frame
Writes $KG_DATA/outputs/mirage/<cam>.json (raw per view) and prints a pooled summary.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

import cactus
import paths

HERE = Path(__file__).parent
OUT = paths.OUT / "mirage"
COLS, ROWS, OVERLAP = 3, 2, 0.2


def tiles(img):
    W, H = img.size
    tw, th = W / (COLS - (COLS - 1) * OVERLAP), H / (ROWS - (ROWS - 1) * OVERLAP)
    for r in range(ROWS):
        for c in range(COLS):
            x0, y0 = int(c * tw * (1 - OVERLAP)), int(r * th * (1 - OVERLAP))
            box = (x0, y0, min(W, int(x0 + tw)), min(H, int(y0 + th)))
            yield f"tile r{r}c{c}", box, img.crop(box)


def side_of(view_box, bbox, W):
    """image side (left / centre / right) of a Mirage box (0-1000 scale inside the view)."""
    x0, _, x1, _ = view_box
    cx = x0 + (bbox[0] + bbox[2]) / 2000 * (x1 - x0)
    return "left" if cx < W / 3 else ("centre" if cx < 2 * W / 3 else "right")


def run(cam, m):
    p = HERE / "signal_dets" / f"ref_{cam}.jpg"
    img = Image.open(p).convert("RGB")
    W, H = img.size
    views = [("full", (0, 0, W, H), img)] + list(tiles(img))
    raw, objs, texts, scene = {}, Counter(), Counter(), defaultdict(Counter)
    for name, box, im in views:
        r = m.describe(im)
        for o in r.get("objects", []) + r.get("regions", []):
            o.pop("mask", None)
        raw[name] = {"box": box, **r}
        for k, v in (r.get("scene") or {}).items():
            if name == "full":
                scene[k][str(v)] += 1
        for o in r.get("objects", []) + r.get("regions", []):
            col = (o.get("description") or {}).get("color", "")
            where = side_of(box, o["bbox"], W) if "bbox" in o else o.get("position", "?")
            objs[(o["name"], where, col)] += 1
        for t in r.get("text", []):
            texts[(t.get("text") or t.get("value") or json.dumps(t))] += 1
        print(f"  {cam} {name}: {len(r.get('objects', []))} objects, text {[t.get('text') for t in r.get('text', [])]}",
              file=sys.stderr, flush=True)
    json.dump(raw, open(OUT / f"{cam}.json", "w"), indent=1, default=str)
    return scene, objs, texts, raw["full"].get("reasoning", "")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cams = sys.argv[1:] or sorted(p.stem[4:] for p in (HERE / "signal_dets").glob("ref_Set_*.jpg"))
    m = cactus.Mirage()
    for cam in cams:
        scene, objs, texts, reasoning = run(cam, m)
        print(f"\n== {cam}")
        print("scene (full frame):", {k: v.most_common(1)[0][0] for k, v in scene.items()})
        print("objects (name, side, colour) x views:")
        for (n, w, c), k in sorted(objs.items(), key=lambda x: (-x[1], x[0])):
            print(f"   {k:3d}  {n} | {w} | {c}")
        print("text read:", dict(texts))
        print("reasoning:", reasoning)
