#!/usr/bin/env bash
# Server inventory for the revision. Read-only; writes one text file.
# Usage:  CAPSTONE_BASE=/path/to/data_root bash scripts/stage2/rv00_inspect_server.sh
set -u
B="${CAPSTONE_BASE:?set CAPSTONE_BASE first}"
OUT="$B/results/revision/server_inventory.txt"
mkdir -p "$(dirname "$OUT")"
{
echo "=== date / host"; date; hostname
echo; echo "=== python + packages"; which python; python --version
python - <<'EOF'
import importlib
for m in ["torch","transformers","peft","accelerate","bitsandbytes","ultralytics","lap","qwen_vl_utils",
          "sentence_transformers","sklearn","networkx","cv2","decord","pandas","scipy","statsmodels","flash_attn"]:
    try:
        x = importlib.import_module(m); print(f"{m:22s}", getattr(x, "__version__", "ok"))
    except Exception as e:
        print(f"{m:22s} MISSING ({type(e).__name__})")
try:
    import torch; print("cuda:", torch.cuda.is_available(), torch.version.cuda)
except Exception: pass
EOF
echo; echo "=== GPUs"; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
echo; echo "=== disk"; df -h "$B" | tail -1
echo; echo "=== top-level"; ls -la "$B"
echo; echo "=== data/"; ls -la "$B/data"
echo; echo "=== data/processed"; ls -la "$B/data/processed" 2>&1
echo; echo "=== annotation folders (all conditions)"
find "$B/data/raw" -maxdepth 3 -type d 2>/dev/null | head -80
echo; echo "=== annotation files"
find "$B/data/raw" -name "*.jsonl" -o -name "*.json" -o -name "*.csv" 2>/dev/null | head -80 | while read f; do echo "$(wc -l < "$f") lines  $f"; done
echo; echo "=== videos per folder"
find "$B/data/videos" -name "*.mp4" 2>/dev/null | sed 's|/[^/]*$||' | sort | uniq -c
echo; echo "=== models/"; ls -la "$B/models"
echo; echo "=== HF cache models"; ls "${HF_HOME:-$B/hf_cache}"/hub 2>/dev/null | head -40
echo; echo "=== results/"; ls "$B/results"; ls "$B/results/sync_for_report" 2>&1 | head -40
echo; echo "=== kg_cache_v3 size"; ls "$B/results/kg_cache_v3" 2>/dev/null | wc -l
echo; echo "=== train/val/test jsonl schema + label/condition counts"
python - "$B" <<'EOF'
import json, sys, collections, os, glob
B = sys.argv[1]
for p in sorted(glob.glob(f"{B}/data/processed/*.jsonl")):
    rows = [json.loads(l) for l in open(p) if l.strip()]
    print(f"\n{p}: {len(rows)} rows; keys={sorted(rows[0].keys()) if rows else None}")
    for k in ("reasoning_type", "condition", "difficulty"):
        print(f"  {k}:", dict(collections.Counter(str(r.get(k)) for r in rows).most_common(12)))
    vp = [r.get("video_path", "") for r in rows[:200]]
    print("  sample video_path:", vp[:2], " exist(first200):", sum(os.path.exists(v) for v in vp if v))
    print("  sample question:", rows[0].get("question"))
for p in sorted(glob.glob(f"{B}/data/raw/**/*.jsonl", recursive=True))[:3]:
    d = json.loads(next(l for l in open(p) if l.strip()))
    print(f"\n{p} first-record keys: {sorted(d.keys())}")
    print("  ", {k: (str(v)[:80]) for k, v in d.items()})
EOF
echo; echo "=== HF login"; huggingface-cli whoami 2>&1 | head -3
} > "$OUT" 2>&1
echo "Wrote $OUT  ($(wc -l < "$OUT") lines). Send this file back."
