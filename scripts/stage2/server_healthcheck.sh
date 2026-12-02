#!/usr/bin/env bash
# server_healthcheck.sh — read-only diagnostic. Run this BEFORE any GPU job.
# Does not modify anything. Safe to run any time.
#
# Usage (from inside the repo, on the server, with the capstone conda env active):
#   bash scripts/stage2/server_healthcheck.sh [BASE_DIR] [REPO_DIR]
# Defaults to $BASE_DIR / $REPO_DIR env vars, or the current directory —
# pass explicit paths (or set the env vars) to point at your project checkout.

set -uo pipefail

BASE_DIR="${1:-${BASE_DIR:-.}}"
REPO_DIR="${2:-${REPO_DIR:-$BASE_DIR}}"

PASS=0
FAIL=0
WARN=0
pass() { echo "  [PASS] $1"; PASS=$((PASS+1)); }
fail() { echo "  [FAIL] $1"; FAIL=$((FAIL+1)); }
warn() { echo "  [WARN] $1"; WARN=$((WARN+1)); }

echo "=================================================================="
echo "SERVER HEALTHCHECK"
echo "BASE_DIR=$BASE_DIR"
echo "REPO_DIR=$REPO_DIR"
echo "date: $(date)"
echo "=================================================================="

echo; echo "--- 1. conda / python env ---"
echo "  which python: $(which python 2>/dev/null || echo NOT FOUND)"
python --version 2>&1 | sed 's/^/  /'
echo "  CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-<not set>}"
if [ "${CONDA_DEFAULT_ENV:-}" = "capstone" ]; then pass "capstone env is active"; else warn "capstone env NOT active (CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-unset}) — run 'conda activate capstone' first"; fi

echo; echo "--- 2. GPU ---"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | sed 's/^/  /'
  pass "nvidia-smi ran"
else
  fail "nvidia-smi not found"
fi

echo; echo "--- 3. disk space ---"
df -h / 2>/dev/null | sed 's/^/  /'
df -h "${CAPSTONE_BASE:-.}" 2>/dev/null | sed "s/^/  /" || warn "data root not found"

echo; echo "--- 4. python packages ---"
python - <<'PYEOF'
import importlib
mods = ["torch","transformers","peft","cv2","networkx","loguru","tqdm",
        "qwen_vl_utils","ultralytics","pandas","scipy"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", "?")
        print(f"  [PASS] {m} {v}")
    except Exception as e:
        print(f"  [FAIL] {m}: {e}")
try:
    import torch
    print(f"  [INFO] CUDA available: {torch.cuda.is_available()}  "
          f"device_count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
except Exception as e:
    print(f"  [FAIL] torch CUDA check: {e}")
PYEOF

echo; echo "--- 5. data root ---"
for p in "data/videos" "data/morning_attribution.csv" "models/base_model" "models/baseline_adapter"; do
  if [ -e "$BASE_DIR/$p" ]; then pass "$p exists"; else fail "$BASE_DIR/$p MISSING"; fi
done
echo "  video sets found:"
ls "$BASE_DIR/data/videos" 2>/dev/null | sed 's/^/    /' || echo "    (none / dir missing)"

echo; echo "--- 6. KG cache (critical: avoids rebuilding YOLO detections from scratch) ---"
if [ -d "$BASE_DIR/results/kg_cache_v3" ]; then
  n=$(ls "$BASE_DIR/results/kg_cache_v3" 2>/dev/null | wc -l)
  if [ "$n" -gt 0 ]; then pass "kg_cache_v3 has $n cached clip JSONs"; else fail "kg_cache_v3 exists but is EMPTY"; fi
else
  fail "kg_cache_v3 directory MISSING — full re-run would need to rebuild every KG (slow)"
fi

echo; echo "--- 7. existing per-set KG-v3 answer CSVs (condition D source) ---"
for s in Set_26 Set_30 Set_33 Set_34 Set_35; do
  f="$BASE_DIR/results/eval/E006_GraphRAGv3_${s}.csv"
  if [ -f "$f" ]; then pass "$f  ($(wc -l < "$f") lines)"; else fail "$f MISSING"; fi
done

echo; echo "--- 8. ablation B/C existing CSVs (needed for --skip_b/--skip_c) ---"
for f in B_ColorOnly_FT_answers.csv C_ColorRoad_FT_answers.csv; do
  p="$BASE_DIR/results/ablation/$f"
  if [ -f "$p" ]; then pass "$f  ($(wc -l < "$p") lines)"; else fail "$f MISSING"; fi
done

echo; echo "--- 9. sync_for_report source-of-truth CSVs (back the submitted numbers) ---"
for f in overall_judged.csv overall_rejudged.csv overall_baseline_noKG_judged.csv \
         overall_baseline_noKG_answers.csv ablation_FT_rejudged.csv ablation_FT_judged.csv; do
  p="$BASE_DIR/results/sync_for_report/$f"
  if [ -f "$p" ]; then pass "$f  ($(wc -l < "$p") lines)"; else fail "$f MISSING"; fi
done

echo; echo "--- 10. HuggingFace model cache ---"
HF_HOME_CHECK="${HF_HOME:-$BASE_DIR/hf_cache}"
echo "  HF_HOME=$HF_HOME_CHECK"
echo "  (note: base VLM inference loads models/base_model directly, NOT via HF_HOME —"
echo "   only the judge model actually needs this cache)"
JUDGE_SNAP=$(find "$HF_HOME_CHECK/hub/models--Qwen--Qwen2.5-14B-Instruct/snapshots" \
             -maxdepth 1 -mindepth 1 2>/dev/null | head -1)
if [ -n "$JUDGE_SNAP" ]; then
  n_shards=$(find "$JUDGE_SNAP" -iname "*.safetensors" 2>/dev/null | wc -l)
  size=$(du -shL "$JUDGE_SNAP" 2>/dev/null | cut -f1)
  broken=$(find -L "$JUDGE_SNAP" -iname "*.safetensors" -size 0 2>/dev/null | wc -l)
  echo "  snapshot: $JUDGE_SNAP"
  echo "  safetensors shards: $n_shards   total size (following symlinks): $size   zero-byte/broken: $broken"
  if [ "$n_shards" -gt 0 ] && [ "$broken" -eq 0 ]; then
    pass "Qwen2.5-14B-Instruct (judge) looks complete"
  else
    fail "Qwen2.5-14B-Instruct (judge) snapshot present but shards missing/broken"
  fi
else
  fail "Qwen2.5-14B-Instruct (judge) NOT found under $HF_HOME_CHECK/hub/"
fi

echo; echo "--- 11. YOLO weights (yolov8n.pt) ---"
found_yolo=$(find "$BASE_DIR" "$HOME" -maxdepth 5 -iname "yolov8n.pt" 2>/dev/null | head -3)
if [ -n "$found_yolo" ]; then
  echo "$found_yolo" | sed 's/^/  found: /'
  pass "yolov8n.pt found"
else
  warn "yolov8n.pt not found near BASE_DIR/HOME — ultralytics will try to download it (needs internet)"
fi

echo; echo "--- 12. repo code sanity (run AFTER you scp the new files over) ---"
if [ -d "$REPO_DIR/src/kg" ]; then
  ( cd "$REPO_DIR" && python -c "
import sys; sys.path.insert(0,'src/kg')
import kg_prompt, kg_features
print('  [PASS] kg_prompt, kg_features import OK')
import graphrag_eval_v3, ablation_study
print('  [PASS] graphrag_eval_v3, ablation_study import OK (torch/cv2/etc. all resolved)')
" ) || fail "repo code import failed — see traceback above"
else
  fail "$REPO_DIR/src/kg not found — is REPO_DIR correct?"
fi

echo; echo "--- 13. tmux sessions (stale/zombie jobs?) ---"
tmux ls 2>/dev/null | sed 's/^/  /' || echo "  no tmux sessions running"

echo
echo "=================================================================="
echo "SUMMARY: $PASS pass / $WARN warn / $FAIL fail"
echo "Paste this ENTIRE output back before we run anything expensive."
echo "=================================================================="
