"""
rv10 — VLM inference for every revision condition. One model load runs any
number of conditions back to back; each condition writes its own CSV and
resumes if interrupted.

Conditions
  none            question only (no-context baseline)
  instruct        generic grounding instruction, no facts (prompt-only baseline)
  v1_flat         old 5-field record, keyword retrieval, no router (old paper's condition D)
  v1_router       old 5-field record + old regex router (old paper's E, predicted)
  frames          same frames as `clahe` passed as an image list, no enhancement (control for clahe)
  clahe           CLAHE-enhanced frames (image-enhancement baseline)
  selfcaption     two-pass: the VLM captions the clip, the caption is the context
  stsg              STSG, NO router (entity-linked retrieval)          <- the method
  stsg_router       ablation: + learned question-type router (train split)
  stsg_oracle       ablation: + ground-truth question type (router upper bound)
  stsg_notemporal   ablation: no temporal window / temporal ranking
  stsg_flat         ablation: no traversal (all linked-type facts, unranked)
  stsg_norelations  ablation: no agent-agent / agent-layout / knowledge relation triples
  stsg_noknowledge  ablation: MUTCD knowledge layer removed
  stsg_embed        variant: + embedding anchor linker
  stsg_af           answer-first context (stsg/summary.py, 3d): plain-sentence facts + <= 6 triples; use with
                    --graph_tag _det (v3 graphs)

Backbones: qwen3b_ft (paper backbone), qwen3b_zs, qwen7b_zs

  python scripts/stage2/rv10_infer.py --backbone qwen3b_ft --conditions none stsg --sample_per_qtype 5   # smoke
  python scripts/stage2/rv10_infer.py --backbone qwen3b_ft --conditions none v1_flat v1_router stsg stsg_router
Outputs: results/revision/runs/<backbone>/<condition>__<questions>.csv
"""

import argparse
import csv
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import rv_common as R

CONDITIONS = ["none", "instruct", "v1_flat", "v1_router", "frames", "clahe", "selfcaption",
              "stsg", "stsg_router", "stsg_oracle", "stsg_notemporal", "stsg_flat",
              "stsg_norelations", "stsg_noknowledge", "stsg_embed", "stsg_af",
              "audit_all", "audit_verified", "audit_human",   # experiment 1a (rv23_oracle_prep.py)
              "loo_gt", "loo_other"]                           # headroom test (rv29_loo_prep.py)
BACKBONES = {
    "qwen3b_ft": ("models/base_model", "models/baseline_adapter"),
    "qwen3b_zs": ("models/base_model", None),
    "qwen7b_zs": ("Qwen/Qwen2.5-VL-7B-Instruct", None),
}
VIDEO_FPS = 1.0   # identical to the old runs (run_kg_overall.py / run_baseline_overall.py)
FRAME_LIST_N = 10  # frames for the image-list conditions (≈ 1 fps over a 10 s clip)

INSTRUCT = ("Answer using only what is visible in the video. Pay attention to the colours of "
            "buildings, road markings, which vehicles appear, where they are in the frame and "
            "the order and timing of events.")
CAPTION_PROMPT = ("Describe this traffic video in detail: the colour of the buildings, the road "
                  "markings in the central lane, the lighting and road surface, and every vehicle "
                  "or pedestrian, where it is in the frame and when it moves, enters or leaves.")
FIELDS = ["question_id", "video_file_path", "set", "qtype", "question", "generated_answer",
          "actual_answer", "condition", "backbone", "route", "context_used", "n_triples", "context"]


# ── model ──────────────────────────────────────────────────────────────────

def load_vlm(B, backbone):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    base, adapter = BACKBONES[backbone]
    base = str(B / base) if base.startswith("models/") else base
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(B / adapter))
    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True,
                                              min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
    model.eval()
    return model, processor


def generate(model, processor, video, text, max_new_tokens):
    import torch
    from qwen_vl_utils import process_vision_info
    vid = {"type": "video", "video": video}
    if isinstance(video, str):
        vid["fps"] = VIDEO_FPS
    messages = [{"role": "user", "content": [vid, {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    img_in, vid_in = process_vision_info(messages)
    inputs = processor(text=[prompt], images=img_in, videos=vid_in, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
    return processor.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


# ── frame-list inputs (frames / clahe) ─────────────────────────────────────

def frame_list(video_path, enhance):
    import cv2
    import numpy as np
    from PIL import Image
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    for idx in np.linspace(0, max(0, n - 1), FRAME_LIST_N, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if not ok:
            continue
        if enhance:
            lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            f = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


# ── context builders ───────────────────────────────────────────────────────

class ContextBuilder:
    def __init__(self, B, backbone, model, processor, max_new_tokens, graph_tag="", max_triples=None):
        self.B = B
        self.backbone = backbone
        self.model, self.processor = model, processor
        self.max_new_tokens = max_new_tokens
        self._graphs, self._v1 = {}, {}
        self._router = None
        self._embed = None
        self._oracle = None
        self.max_triples = max_triples
        self.gdir = B / "results" / "revision" / "stsg" / ("graphs" + graph_tag)
        if not self.gdir.is_dir():
            sys.exit(f"ERROR: {self.gdir} missing (rv02_build_stsg.py --tag {graph_tag} --graphs_only)")
        self.capdir = R.out_dir(B, "captions", backbone)

    def router(self):
        if self._router is None:
            from stsg.router import Router
            p = self.B / "results" / "revision" / "router" / "router.joblib"
            if not p.exists():
                sys.exit(f"ERROR: {p} missing — run scripts/stage2/rv01_train_router.py first")
            self._router = Router.load(p)
        return self._router

    def stsg(self, key):
        if key not in self._graphs:
            from stsg.graph import load_graph
            p = self.gdir / f"{key}.json"
            self._graphs[key] = load_graph(p) if p.exists() else None
        return self._graphs[key]

    def v1_graph(self, set_name, vfp):
        import networkx as nx
        k = f"{set_name}/{Path(vfp).name}"
        if k not in self._v1:
            p = self.B / "results" / "kg_cache_v3" / f"{k.replace('/', '_')}.json"
            G = None
            if p.exists():
                d = json.load(open(p))
                G = nx.Graph()
                for n, data in d["nodes"].items():
                    G.add_node(n, **data)
            self._v1[k] = G
        return self._v1[k]

    def caption(self, key, video):
        p = self.capdir / f"{key}.txt"
        if p.exists():
            return p.read_text(encoding="utf-8")
        cap = generate(self.model, self.processor, video, CAPTION_PROMPT, max_new_tokens=256)
        p.write_text(cap, encoding="utf-8")
        return cap

    def build(self, cond, r, video, predicted_route):
        """Return (context_text or None, route_used, n_triples)."""
        from kg_prompt import build_kg_prompt, predicted_route as v1_route
        q = r["question"]
        if cond in ("none", "frames", "clahe"):
            return None, "", 0
        if cond == "instruct":
            return INSTRUCT, "", 0
        if cond in ("v1_flat", "v1_router"):
            G = self.v1_graph(r["set"], r["video_file_path"])
            route = v1_route(q) if cond == "v1_router" else None
            return (build_kg_prompt(G, q, route=route) if G is not None else None), route or "", 0
        if cond == "selfcaption":
            return "Video description: " + self.caption(R.clip_key(r["set"], r["video_file_path"]), video), "", 0
        if cond.startswith("loo_"):            # headroom test: other questions' answers (scripts/stage2/rv29_loo_prep.py)
            if getattr(self, "_loo", None) is None:
                self._loo = json.load(open(self.B / "results" / "revision" / "loo_context.json"))
            return self._loo.get(f"{r['set']}|{r['question_id']}", {}).get(cond), "", 0
        if cond.startswith("audit_"):          # experiment 1a: human-audited facts (scripts/stage2/rv23_oracle_prep.py)
            if self._oracle is None:
                self._oracle = json.load(open(self.B / "results" / "revision" / "fact_audit" / "oracle_context.json"))
            return self._oracle.get(R.clip_key(r["set"], r["video_file_path"]), {}).get(cond), "", 0
        # STSG family
        from stsg.retrieve import retrieve
        G = self.stsg(R.clip_key(r["set"], r["video_file_path"]))
        if G is None:
            return None, "NO_GRAPH", 0
        if cond == "stsg_af":
            from stsg.summary import answer_first
            text, n = answer_first(G, q)
            return text, "", n
        route = {"stsg_oracle": r["qtype"], "stsg_router": predicted_route}.get(cond)
        kw = {}
        if cond == "stsg_noknowledge":
            G = G.subgraph([n for n, d in G.nodes(data=True) if d["ntype"] != "Knowledge"])
        elif cond == "stsg_norelations":
            kw["use_relations"] = False
        elif cond == "stsg_notemporal":
            kw["use_temporal"] = False
        elif cond == "stsg_flat":
            kw["use_traversal"] = False
        elif cond == "stsg_embed":
            if self._embed is None:
                from stsg.retrieve import EmbedLinker
                self._embed = EmbedLinker()
            kw["embed_linker"] = self._embed
        if self.max_triples:   # memory cap for 11 GB GPUs: fewer ranked nodes, relations keep their budget
            from stsg import config as SC
            kw["top_k"] = max(1, self.max_triples - SC.TOP_K_RELATIONS)
        res = retrieve(G, q, route=route, **kw)
        return (res.text or None), route or "", len(res.triples)


def select_rows(rows, args):
    if args.sample_per_qtype:
        by = defaultdict(list)
        for r in rows:
            by[r["qtype"]].append(r)
        return [r for qt in sorted(by) for r in by[qt][:args.sample_per_qtype]]
    return rows[:args.limit] if args.limit else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--backbone", choices=list(BACKBONES), default="qwen3b_ft")
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, required=True)
    ap.add_argument("--questions", default=None, help="default: morning test (overall_judged.csv)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sample_per_qtype", type=int, help="smoke test: first N questions of each qtype")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--suffix", default="", help="added to output names, e.g. _smoke or _rep2")
    ap.add_argument("--max_triples", type=int,
                    help="cap stsg* contexts (not stsg_af) at about this many triples: top_k = N - TOP_K_RELATIONS. "
                         "Deviation from the frozen v2 condition (default 14 + 6); use only with a --suffix like _cap15")
    ap.add_argument("--graph_tag", default="",
                    help="graph folder suffix, e.g. _det for the detector (v3) graphs; added to the names of "
                         "stsg* outputs (stsg_det__...) so v2 and v3 runs never share a file")
    ap.add_argument("--retry_errors", action="store_true",
                    help="remove rows whose answer starts with ERROR (e.g. CUDA OOM) and run them again")
    args = ap.parse_args()

    B = R.base_dir(args.base_dir)
    qpath = Path(args.questions) if args.questions else R.default_test_csv(B)
    if not qpath.is_absolute() and not qpath.exists():
        qpath = B / qpath
    rows = select_rows(R.load_questions(qpath), args)
    odir = R.out_dir(B, "runs", args.backbone)
    print(f"{len(rows)} questions from {qpath.name}; backbone={args.backbone}; conditions={args.conditions}", flush=True)

    model, processor = load_vlm(B, args.backbone)
    if args.max_triples and "_cap" not in args.suffix:
        sys.exit("--max_triples changes the stsg condition: add a --suffix such as _cap15")
    ctx = ContextBuilder(B, args.backbone, model, processor, args.max_new_tokens, args.graph_tag, args.max_triples)
    routes = {}
    if "stsg_router" in args.conditions:
        preds = ctx.router().predict([r["question"] for r in rows])
        routes = {r["question_id"] + "|" + r["set"]: p for r, p in zip(rows, preds)}

    for cond in args.conditions:
        tag = args.graph_tag if cond.startswith("stsg") else ""
        out = odir / f"{cond}{tag}__{qpath.stem}{args.suffix}.csv"
        R.guard_output(out)
        done = set()
        if out.exists():
            kept = list(csv.DictReader(open(out, encoding="utf-8")))
            if args.retry_errors:
                ok = [d for d in kept if not d["generated_answer"].startswith("ERROR")]
                if len(ok) < len(kept):
                    print(f"{out.name}: dropping {len(kept) - len(ok)} ERROR rows to retry", flush=True)
                    with open(out, "w", newline="", encoding="utf-8") as f:
                        w0 = csv.DictWriter(f, fieldnames=FIELDS)
                        w0.writeheader()
                        w0.writerows(ok)
                kept = ok
            done = {(d["question_id"], d["set"]) for d in kept}
        fout = open(out, "a", newline="", encoding="utf-8")
        w = csv.DictWriter(fout, fieldnames=FIELDS)
        if not done:
            w.writeheader()
        t0, n_new, n_ctx = time.time(), 0, 0
        print(f"\n=== {cond} -> {out.name} ({len(done)} done)", flush=True)
        for i, r in enumerate(rows):
            if (r["question_id"], r["set"]) in done:
                continue
            context, route, n_tr = None, "", 0
            try:
                vp = r.get("video_abs") or R.find_video_path(B, r["set"], r["video_file_path"])
                if not vp:
                    raise FileNotFoundError(f"{r['set']}/{r['video_file_path']}")
                video = frame_list(vp, enhance=(cond == "clahe")) if cond in ("frames", "clahe") else vp
                context, route, n_tr = ctx.build(cond, r, video, routes.get(r["question_id"] + "|" + r["set"]))
                text = f"{context}\n\nQuestion: {r['question']}" if context else r["question"]
                ans = generate(model, processor, video, text, args.max_new_tokens)
            except Exception as e:
                ans = f"ERROR: {e}"
                traceback.print_exc()
                import torch
                torch.cuda.empty_cache()   # an OOM otherwise leaves fragments that make the next question fail too
            n_ctx += context is not None
            w.writerow({"question_id": r["question_id"], "video_file_path": r["video_file_path"],
                        "set": r["set"], "qtype": r["qtype"], "question": r["question"],
                        "generated_answer": ans, "actual_answer": r.get("actual_answer", ""),
                        "condition": cond + tag, "backbone": args.backbone, "route": route or "",
                        "context_used": context is not None, "n_triples": n_tr, "context": context or ""})
            fout.flush()
            n_new += 1
            if n_new % 50 == 0:
                el = time.time() - t0
                print(f"  [{n_new}] {el / n_new:.2f}s/q  context-rate {n_ctx / n_new:.2f}", flush=True)
        fout.close()
        print(f"=== {cond}: {n_new} new rows in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
