"""
rv35 -- AUTOMATIC static layer draft per camera (representation lab, 2026-11-16). Blind to the questions.

For each camera, on 3 frames from different clips (static things are in all of them; passing vehicles are not):
  1. open-vocabulary detection (Grounding DINO) of a FIXED vocabulary of static scene objects, chosen from the
     question-needs categories (rv33), never from dataset answers. An object counts if it is found in >= 2 of the
     3 frames; its count is the median over frames; position = image third (left / centre / right) and depth
     (near / middle / far by the box bottom).
  2. the VLM (Qwen2.5-VL 3B, zero-shot) describes the FIXED scene from a fixed prompt (vehicles / people ignored).
Writes results/revision/static_auto/<camera>.json:
  {"detections": [{"object", "count", "where", "support"}], "vlm_lines": [...], "draft_facts": [...]}
and preview_<camera>.jpg with the boxes. A human later only confirms / deletes lines (timed).

  python scripts/stage2/rv35_static_auto.py --sets Set_11 Set_14 Set_28
"""

import argparse
import json
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

import rv_common as R

# fixed vocabulary: static things the question categories ask about (signs_markings, static_scene, road_layout,
# traffic_light, weather_light). Grounding DINO prompt groups (<= ~8 phrases each keep the text short).
VOCAB = [
    ["crosswalk", "zebra crossing", "stop line", "lane arrow marking", "painted X road marking"],
    ["traffic light", "pedestrian signal", "railroad crossing sign", "railway crossing barrier", "stop sign",
     "yellow warning sign", "street name sign", "speed limit sign"],
    ["palm tree", "tree", "bush", "grass"],
    ["street lamp", "fire hydrant", "bench", "bus stop shelter", "traffic cone", "construction barricade",
     "bollard", "fence"],
    ["railway track", "bridge", "overhead gantry", "road median", "sidewalk", "bicycle lane"],
    ["building", "parking garage", "tower block", "shop front", "billboard", "construction site"],
]
VLM_PROMPT = ("This is a fixed traffic camera. Describe only the FIXED scene, ignore all vehicles and people. "
              "Answer in short lines of the form 'item: description', one per line, covering: road type "
              "(straight road, intersection, ...), number of lanes in each direction, median or divider, "
              "crossings (pedestrian crosswalk, railway crossing), rail or tram tracks, traffic signals, signs "
              "(type, colour, readable text), road markings, trees (type and how many), buildings (where, what "
              "kind, readable names), construction, street furniture, and where the camera stands.")


def frames_for(B, rows, cam, n=3):
    clips = sorted({r["video_file_path"] for r in rows if r["set"] == cam})
    paths = [p for p in (R.find_video_path(B, cam, c) for c in clips) if p]
    out = []
    for p in [paths[i] for i in np.linspace(0, len(paths) - 1, min(n, len(paths))).astype(int)]:
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) // 2))
        ok, f = cap.read()
        cap.release()
        if ok:
            out.append(f)
    return out


def detect(model, proc, frame, phrases, device, box_thr=0.35, text_thr=0.25):
    import torch
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    text = ". ".join(phrases) + "."
    inputs = proc(images=img, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs)
    kw = dict(target_sizes=[img.size[::-1]], text_threshold=text_thr)
    try:
        res = proc.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=box_thr, **kw)[0]
    except TypeError:                                       # newer transformers renamed box_threshold
        res = proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=box_thr, **kw)[0]
    labels = res.get("text_labels", res.get("labels"))
    dets = []
    for box, score, lab in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), labels):
        lab = str(lab).strip()
        # map the (possibly partial) returned phrase back to the vocabulary phrase it belongs to
        match = next((p for p in phrases if lab and (lab in p or p in lab)), None)
        if match:
            dets.append((match, box.tolist(), float(score)))
    return dets


def nms(dets, iou=0.5):
    keep = []
    for d in sorted(dets, key=lambda d: -d[2]):
        x1, y1, x2, y2 = d[1]
        ok = True
        for k in keep:
            if k[0] != d[0]:
                continue
            a1, b1, a2, b2 = k[1]
            ix, iy = max(0, min(x2, a2) - max(x1, a1)), max(0, min(y2, b2) - max(y1, b1))
            inter = ix * iy
            if inter / ((x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - inter + 1e-6) > iou:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep


def where(boxes, W, H):
    cx = np.median([(b[0] + b[2]) / 2 for b in boxes]) / W
    by = np.median([b[3] for b in boxes]) / H
    lr = "left" if cx < 1 / 3 else ("centre" if cx < 2 / 3 else "right")
    depth = "near" if by > 0.8 else ("middle distance" if by > 0.6 else "far")
    return f"{lr}, {depth}"


def vlm_describe(B, frame, device_map="auto"):
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    base = str(B / "models" / "base_model")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16, device_map=device_map)
    # a smaller image than for QA (fits 11 GB): the fixed scene does not need full resolution
    proc = AutoProcessor.from_pretrained(base, min_pixels=256 * 28 * 28, max_pixels=640 * 28 * 28)
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": VLM_PROMPT}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    im, vi = process_vision_info(msgs)
    inputs = proc(text=[prompt], images=im, videos=vi, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=300, do_sample=False, temperature=None, top_p=None, top_k=None)
    text = proc.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    del model
    torch.cuda.empty_cache()
    return [l.strip(" -*") for l in text.splitlines() if ":" in l and l.strip(" -*")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--questions", default="results/revision/questions_dev.jsonl", help="only used to find videos")
    ap.add_argument("--gdino", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip_vlm", action="store_true")
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    B = R.base_dir(args.base_dir)
    rows = R.load_questions(B / args.questions)
    odir = R.out_dir(B, "static_auto")
    gproc = AutoProcessor.from_pretrained(args.gdino)
    gmodel = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino).to(args.device).eval()
    frames = {cam: frames_for(B, rows, cam) for cam in args.sets}

    results = {}
    for cam, fs in frames.items():
        if not fs:
            print(f"{cam}: no frames, skipped")
            continue
        H, W = fs[0].shape[:2]
        per_frame = []
        for f in fs:
            d = []
            for group in VOCAB:
                d += detect(gmodel, gproc, f, group, args.device)
            per_frame.append(nms(d))
        by_obj = defaultdict(list)                       # object -> [(frame idx, boxes)]
        for k, d in enumerate(per_frame):
            groups = defaultdict(list)
            for lab, box, _ in d:
                groups[lab].append(box)
            for lab, boxes in groups.items():
                by_obj[lab].append((k, boxes))
        dets = []
        for lab, hits in by_obj.items():
            support = len(hits) / len(fs)
            if support < 2 / 3:
                continue
            dets.append({"object": lab, "count": int(np.median([len(b) for _, b in hits])),
                         "where": where([b for _, bs in hits for b in bs], W, H), "support": round(support, 2)})
        dets.sort(key=lambda d: d["object"])
        prev = fs[0].copy()
        for lab, box, sc in per_frame[0]:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(prev, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(prev, f"{lab} {sc:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(str(odir / f"preview_{cam}.jpg"), prev)
        results[cam] = {"camera": cam, "frames": len(fs), "detections": dets, "vlm_lines": [],
                        "draft_facts": [f"{d['object']}: {d['count']} detected ({d['where']})" for d in dets]}
        json.dump(results[cam], open(odir / f"{cam}.json", "w"), indent=1)      # saved before the VLM step
        print(f"{cam}: " + "; ".join(f"{d['object']} x{d['count']} ({d['where']})" for d in dets), flush=True)

    del gmodel
    torch.cuda.empty_cache()
    for cam, res in results.items():
        try:
            res["vlm_lines"] = [] if args.skip_vlm else vlm_describe(B, frames[cam][0])
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{cam}: VLM out of memory, detections kept without a description", flush=True)
        res["draft_facts"] = ([f"{d['object']}: {d['count']} detected ({d['where']})" for d in res["detections"]]
                              + [f"described: {l}" for l in res["vlm_lines"]])
        json.dump(res, open(odir / f"{cam}.json", "w"), indent=1)
        print(f"\n{cam} VLM:\n  " + "\n  ".join(res["vlm_lines"]), flush=True)
    print(f"\nwrote {odir}")


if __name__ == "__main__":
    main()
