"""
rv37 -- ask your own questions about ONE clip and see how a text-only model answers from each representation.

The model (Qwen2.5-VL-3B, text only, NO video) gets one representation of the clip + your question, for every
representation in the clip's folder (R1 ... R10) and once with no representation ("none"). Same prompt as rv36.

  python scripts/stage2/rv37_ask.py --clip_dir $CAPSTONE_BASE/tmp/rep_compare/Set_28__clip_000
Type a question, Enter -> 11 answers. Empty line = quit. Everything is also appended to ask_log.txt in the folder.
"""

import argparse
from pathlib import Path

import rv_common as R

PROMPT = ("You cannot see the video. Below is an automatically extracted description of a 10-second traffic "
          "video from a fixed camera.\n\n{rep}\n\nAnswer the question in one short sentence, using only the "
          "description. If the description does not contain the information, answer 'unknown'.\n"
          "Question: {q}")
PROMPT_NONE = ("Answer the question about a 10-second traffic video from a fixed camera in one short sentence. "
               "If you cannot know, answer 'unknown'.\nQuestion: {q}")
ORDER = ["R1_current_graph", "R2_layered", "R3_frame_diff", "R4_tables", "R5_narrative", "R6_event_graph",
         "R7_snapshots", "R8_grid", "R9_json", "R10_neo4j"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir")
    ap.add_argument("--clip_dir", required=True)
    ap.add_argument("--max_chars", type=int, default=9000)
    args = ap.parse_args()
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    B = R.base_dir(args.base_dir)
    cdir = Path(args.clip_dir)
    reps = {k: (cdir / f"{k}.txt").read_text(encoding="utf-8") for k in ORDER if (cdir / f"{k}.txt").exists()}
    base = str(B / "models" / "base_model")
    print("loading the model ...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="auto")
    proc = AutoProcessor.from_pretrained(base)
    model.eval()

    def ask(text):
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[prompt], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60, do_sample=False, temperature=None, top_p=None,
                                 top_k=None)
        return proc.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    log = open(cdir / "ask_log.txt", "a", encoding="utf-8")
    print(f"clip {cdir.name}: {len(reps)} representations. Ask a question (empty line = quit).", flush=True)
    while True:
        try:
            q = input("\nQ> ").strip()
        except EOFError:
            break
        if not q:
            break
        log.write(f"\nQ: {q}\n")
        for name in ["none"] + list(reps):
            text = PROMPT_NONE.format(q=q) if name == "none" else PROMPT.format(rep=reps[name][: args.max_chars], q=q)
            a = ask(text)
            line = f"  {name:<18} {a}"
            print(line, flush=True)
            log.write(line + "\n")
        log.flush()
    log.close()


if __name__ == "__main__":
    main()
