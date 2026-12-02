"""
mark_rois -- correct or add the marks for lights / barriers of one camera (normally already done; see CHECK_*.jpg).

  python mark_rois.py --clip Set_14__clip_001

  click        = a traffic light (centre of a lit lamp facing the camera)
  drag a box   = where a railway barrier arm lies when it is DOWN
  u = undo     s = save and quit     q = quit without saving
Existing marks are shown in green (lights) / yellow (barriers). Names are given automatically.
"""

import argparse
import json
from pathlib import Path

import cv2
import paths

SHOW_W = 1600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(paths.PACK))
    ap.add_argument("--clip", required=True)
    args = ap.parse_args()
    cam = args.clip.split("__")[0]
    store_p = Path(__file__).with_name("signal_rois.json")
    store = json.load(open(store_p)) if store_p.exists() else {}
    ref_p = store_p.with_name(store.get("_ref", {}).get(cam, f"ref_{cam}.jpg"))
    if ref_p.exists():
        frame = cv2.imread(str(ref_p))                 # keep marking on the same reference frame
    else:
        cap = cv2.VideoCapture(str(Path(args.pack) / "videos" / f"{args.clip}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
        frame = cap.read()[1]
    s = SHOW_W / frame.shape[1]
    marks = list(store.get(cam, []))
    st = {"down": None}

    def draw():
        img = frame.copy()
        for i, m in enumerate(marks):
            if "box" in m:
                cv2.rectangle(img, tuple(m["box"][:2]), tuple(m["box"][2:]), (0, 255, 255), 2)
                p = tuple(m["box"][:2])
            else:
                cv2.circle(img, (m["x"], m["y"]), 12, (0, 255, 0), 2)
                p = (m["x"], m["y"])
            cv2.putText(img, str(i + 1), (p[0] + 14, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(f"{cam}: click = light, drag = barrier, u undo, s save, q quit", cv2.resize(img, None, fx=s, fy=s))

    def on_mouse(ev, x, y, *_):
        x, y = int(x / s), int(y / s)
        if ev == cv2.EVENT_LBUTTONDOWN:
            st["down"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and st["down"]:
            x0, y0 = st["down"]
            st["down"] = None
            if abs(x - x0) > 6 or abs(y - y0) > 6:
                n = sum("box" in m for m in marks) + 1
                marks.append({"kind": "barrier", "name": f"barrier {n}",
                              "box": [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]})
            else:
                n = sum("box" not in m for m in marks) + 1
                marks.append({"kind": "traffic_light", "name": f"light {n}", "x": x, "y": y})
            draw()

    draw()
    cv2.setMouseCallback(f"{cam}: click = light, drag = barrier, u undo, s save, q quit", on_mouse)
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == ord("u") and marks:
            marks.pop()
            draw()
        elif k == ord("s"):
            store[cam] = marks
            if not ref_p.exists():
                cv2.imwrite(str(ref_p), frame)
            store.setdefault("_ref", {})[cam] = ref_p.name
            json.dump(store, open(store_p, "w"), indent=1)
            print(f"saved {len(marks)} marks for {cam}")
            break
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
