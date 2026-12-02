# Revision runbook (server)

Everything runs on the server. Outputs go to `$CAPSTONE_BASE/results/revision/`.
Nothing here writes into `results/sync_for_report/` (the old paper's numbers).
**Graph building is CPU-only now (no YOLO).** Only VLM inference and the judges need a GPU.

## 0. One-time setup

On the **laptop** (Git Bash), copy the code over:
```bash
ssh user@gpu-server "mkdir -p /path/to/data_root/code_rev"
cd <repo>
scp -r src scripts tests docs user@gpu-server:/path/to/data_root/code_rev/
```
Re-run the `scp` line after any code change (e.g. when `config.py` is frozen before Batch B).

On the **server**:
```bash
conda activate capstone
export CAPSTONE_BASE=/path/to/data_root
export HF_HOME=$CAPSTONE_BASE/hf_cache
export TMUX_TMPDIR=$CAPSTONE_BASE/tmux-tmp
tmux new -s rev            # later: tmux attach -t rev
cd $CAPSTONE_BASE/code_rev
pip install scipy scikit-learn sentence-transformers
python -m pytest tests/test_stsg.py -q        # should print "15 passed"
```
`GPU_A` / `GPU_B` below = two free GPU indices from `nvidia-smi`.

---

## Batch A — no test-set runs yet; send back everything marked 📤

### A1. Inventory (1 min)
```bash
bash scripts/stage2/rv00_inspect_server.sh
```
📤 `results/revision/server_inventory.txt`

### A2. Learned router — used only as an ablation now (CPU, minutes)
```bash
mkdir -p $CAPSTONE_BASE/results/revision/router
python scripts/stage2/rv01_train_router.py 2>&1 | tee $CAPSTONE_BASE/results/revision/router/train_log.txt
```
📤 `results/revision/router/train_log.txt`

### A3. Dev split: graphs + tuning (CPU, ~150 clips × a few s)
```bash
python scripts/stage2/rv02_build_stsg.py --split dev
python scripts/stage2/rv03_graph_check.py --questions results/revision/questions_dev.jsonl
python scripts/stage2/rv03_graph_check.py --questions results/revision/questions_dev.jsonl --sweep_motion
python scripts/stage2/rv03_graph_check.py --questions results/revision/questions_dev.jsonl --sweep
```
The dev split is camera Set_11 (morning, 59 clips, never used before); its videos must be
downloaded first (1.6 GB). Splits are defined once in `scripts/stage2/rv_common.py` (`SPLITS`).
📤 the output of the last three commands + `results/revision/stsg/build_summary_*dev*.json`
📤 also zip 5 images from `results/revision/stsg/background/` (to check the vehicle-free backgrounds)

### A4. Judge panel on the OLD paper outputs (GPU_B; can run at the same time as A3)
```bash
export CUDA_VISIBLE_DEVICES=GPU_B
OLD="results/sync_for_report/overall_baseline_noKG_judged.csv results/sync_for_report/overall_rejudged.csv results/router_experiment/overall_kg_route-predicted_rejudged.csv results/router_experiment/overall_kg_route-oracle_rejudged.csv"
python scripts/stage2/rv20_judge_panel.py --judge qwen14b --inputs results/sync_for_report/overall_rejudged.csv --check_old
python scripts/stage2/rv20_judge_panel.py --judge phi4     --inputs $OLD
python scripts/stage2/rv20_judge_panel.py --judge gemma27b --inputs $OLD
python scripts/stage2/rv20_judge_panel.py --judge llama70b --inputs $OLD
```
`gemma27b` / `llama70b` are gated: accept the licence on HuggingFace and `huggingface-cli login` once
(or use `--judge mistral24b`). Re-run the same command to resume after an interruption.
📤 terminal output

### A5. Judge-free metric on the old outputs (seconds)
```bash
python scripts/stage2/rv21_judge_free.py \
  --inputs results/sync_for_report/overall_rejudged.csv results/router_experiment/overall_kg_route-predicted_rejudged.csv \
  --baseline results/sync_for_report/overall_baseline_noKG_judged.csv
```
📤 terminal output

---

## Batch B — after I freeze `src/stsg/config.py` from A3 (re-copy the code first)

### B1. Test-set graphs (CPU, 4 processes)
```bash
for k in 0 1 2 3; do python scripts/stage2/rv02_build_stsg.py --shard $k/4 & done; wait
python scripts/stage2/rv03_graph_check.py      # measurement only on test
```

### B2. Smoke test (5 questions per type)
```bash
CUDA_VISIBLE_DEVICES=GPU_A python scripts/stage2/rv10_infer.py --backbone qwen3b_ft --sample_per_qtype 5 --suffix _smoke \
  --conditions none v1_flat stsg stsg_router selfcaption clahe frames
```
📤 zip of `results/revision/runs/qwen3b_ft/*_smoke.csv`

### B3. Full runs (priority order, top to bottom)
```bash
# 1. headline: no context vs old system vs new method (no router)
CUDA_VISIBLE_DEVICES=GPU_A python scripts/stage2/rv10_infer.py --backbone qwen3b_ft --conditions none stsg v1_flat v1_router
# 2. baselines
CUDA_VISIBLE_DEVICES=GPU_B python scripts/stage2/rv10_infer.py --backbone qwen3b_ft --conditions instruct frames clahe selfcaption
# 3. ablations
CUDA_VISIBLE_DEVICES=GPU_A python scripts/stage2/rv10_infer.py --backbone qwen3b_ft \
  --conditions stsg_norelations stsg_noknowledge stsg_notemporal stsg_flat stsg_router stsg_oracle stsg_embed
# 4. noise floor: repeat two conditions
CUDA_VISIBLE_DEVICES=GPU_A python scripts/stage2/rv10_infer.py --backbone qwen3b_ft --conditions none stsg --suffix _rep2
# 5. other backbones
CUDA_VISIBLE_DEVICES=GPU_B python scripts/stage2/rv10_infer.py --backbone qwen7b_zs --conditions none stsg v1_flat
CUDA_VISIBLE_DEVICES=GPU_B python scripts/stage2/rv10_infer.py --backbone qwen3b_zs --conditions none stsg v1_flat
```
Judge everything:
```bash
for J in qwen14b phi4 gemma27b llama70b; do
  python scripts/stage2/rv20_judge_panel.py --judge $J --inputs "results/revision/runs/*/*.csv"
done
python scripts/stage2/rv21_judge_free.py --inputs "results/revision/runs/qwen3b_ft/*.csv" \
  --baseline results/revision/runs/qwen3b_ft/none__overall_judged.csv
```

---

## Batch C — human checks (after B3 headline runs exist)

### C1. Human answer validation (2 annotators, ~4–6 h each)
```bash
python scripts/stage2/rv40_make_validation_sample.py --annotators A1 A2
```
Send `results/revision/human_validation/label_A1.html` to annotator 1 and `label_A2.html` to annotator 2
(rename A1/A2 to their names if you like — use the same names below). They open it in a browser,
label, click **Export CSV**, and return `labels_A1.csv` / `labels_A2.csv`. Put both files back in
`results/revision/human_validation/`, then:
```bash
python scripts/stage2/rv41_human_agreement.py --annotators A1 A2
```
Optional: for items they disagreed on, a third pass (or the two together) can write `labels_ADJ.csv`
(same columns) — rv41 uses it automatically.
📤 `results/revision/human_validation/agreement_report.json`

### C2. Graph-fact audit (1 person, ~100 clips)
```bash
python scripts/stage2/rv42_fact_audit.py make --n_clips 100
```
Copy the whole `results/revision/fact_audit/` folder to the auditor's laptop, open `audit.html`,
mark each fact, answer the three questions per clip, **Export CSV** → `audit_<name>.csv`. Put it back in
`results/revision/fact_audit/`, then:
```bash
python scripts/stage2/rv42_fact_audit.py score
```
📤 `results/revision/fact_audit/audit_report.json` and `consistency.json`
