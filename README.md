# Knowledge-Augmented Video Question Answering for Urban Traffic Surveillance

**From pixel facts to a stored spatio-temporal knowledge graph (KG) on the UDVideoQA benchmark**

Abhinay Prakash (abhinay25010@iiitd.ac.in) · Anwar Dilawar Shaikh (anwars@iiitd.ac.in)
Department of Computer Science and Engineering, IIIT Delhi

The report is in [`paper/main.pdf`](paper/main.pdf) (IEEE format; source `paper/main.tex`).

---

## Overview

The project asks whether facts extracted automatically from a traffic video can help a video-language model
(Qwen2.5-VL-3B) answer questions about it, and in what form those facts should be given. It has three stages:

| Stage | What | Code |
|---|---|---|
| 1. KG-VideoQA | five-field pixel/detector record per clip + question-type router, prompt context for a LoRA-tuned VLM | `src/kg`, `src/eval`, `src/baseline`, `scripts/stage1` |
| 2. Re-evaluation + scene graph | camera-held-out splits, judge-free metric, headroom test, spatio-temporal scene graph (STSG), detector perception, answer-first context | `src/stsg`, `scripts/stage2` |
| 3. Stored layered KG | one `kg.json` per clip (static / state / change / context layers, airplanes), ten text views, offline viewer | `src/kg_reader` |

## Repository layout

```
src/
  kg/          stage 1: pixel facts (colour, road marking), YOLO facts, prompt builder, router, evaluation runs
  eval/        stage 1: evaluation drivers and LLM judges, other-VLM baselines
  baseline/    zero-shot inference and LoRA fine-tuning of Qwen2.5-VL-3B
  data/        dataset download and visualisation helpers
  stsg/        stage 2: spatio-temporal scene graph (perception, calibration, graph, retrieval, router, answer-first context)
  kg_reader/   stage 3: KG builder, text views, viewer
    replab.py           per-object facts, snapshots, lighting, airplanes, R1 (old graph) and the R2/R3 renderers
    scene_state.py      traffic-light state timelines, sky / weather line
    static_auto_build.py  automatic static layer: clean-up, same-location linking (SIFT + RANSAC)
    reps_more.py        renderers R4-R10 (tables, narrative, event graph, snapshots, grid, JSON, Neo4j)
    kg.py               builds the single stored kg.json and renders every view from it
    build_viz.py        offline KG viewer (one HTML page per clip)
    graph_query_eval.py template queries over the property graph
    mark_rois.py, mirage_static.py   manual ROI tool; Mirage side test
    paths.py            data locations (KG_DATA)
    signal_dets/, static_auto/, static_layer.json, signal_rois.json   per-camera assets (detector outputs)
    vendor/             vis-network 9.1.9 (inlined into the viewer, Apache-2.0 / MIT)
scripts/
  stage1/      run the stage 1 systems, re-judge, statistics (McNemar), figures
  stage2/      rv* server scripts (splits, perception, graph checks, inference, judge-free scoring, airplanes, ...)
tests/         unit tests for the scene graph (pytest)
configs/       stage 1 training / inference config
docs/          experiment notes, annotation guide, server run-book
results/       stage 1 result tables (CSV) used for the paper
figures/       stage 1 figures
paper/         IEEE-format report (LaTeX source, figures, PDF)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
python -m pytest -q tests                              # 19 tests
```

GPU steps (VLM inference, LoRA fine-tuning, YOLO11x, Grounding DINO) were run on a GPU server; the stage 3 KG builder
itself runs on a CPU.

## Data

The UDVideoQA videos, frames and questions are **not** included. Get them from the dataset authors
(arXiv:2602.21137). Server scripts read the data root from `CAPSTONE_BASE` (or `--base_dir`); the stage 3 KG builder reads
per-clip packs from `KG_DATA` (see `src/kg_reader/paths.py`):

```
$KG_DATA/rep_pack/       perception_det/<clip>.json (detector tracks), questions_dev.jsonl, videos
$KG_DATA/rep_pack2/      the 20 fair-test clips
$KG_DATA/rep_pack_sky/   airplane detections (scripts/stage2/rv38_sky_objects.py)
$KG_DATA/data_local/perception_det/   perception of all development clips (static layer)
$KG_DATA/outputs/        everything the KG reader writes
```
Reference frames from the videos (`src/kg_reader/signal_dets/ref_*.jpg`, `src/kg_reader/ref_*.jpg`) are needed by the
state and static layers; regenerate them with `scripts/stage2/rv34_signal_detect.py`.

## Running stage 3 (one clip)

```bash
export KG_DATA=/path/to/data
cd src/kg_reader
python scene_state.py --pack $KG_DATA/rep_pack --clip Set_28__clip_000 --out $KG_DATA/outputs/rep_compare
python replab.py      --pack $KG_DATA/rep_pack --clip Set_28__clip_000 --out $KG_DATA/outputs/rep_compare
python kg.py          --pack $KG_DATA/rep_pack --clip Set_28__clip_000 --out $KG_DATA/outputs/rep_compare
python build_viz.py   --pack $KG_DATA/rep_pack --clip Set_28__clip_000     # -> $KG_DATA/outputs/viz/<clip>/index.html
```
`kg.py --render_only` renders all views from an existing `kg.json` alone.

## Server scripts (stages 2-3)

Set `CAPSTONE_BASE` to the data root, then e.g.
`python scripts/stage2/rv30_detector_perception.py --split dev` (YOLO11x + BoT-SORT tracks),
`python scripts/stage2/rv34_signal_detect.py` (traffic-light heads),
`python scripts/stage2/rv35_static_auto.py` (static draft), `python scripts/stage2/rv38_sky_objects.py --tiles` (airplanes),
`python scripts/stage2/rv10_infer.py` (VLM runs), `python scripts/stage2/rv21_judge_free.py` (judge-free scoring).
`docs/REVISION_RUNBOOK.md` gives the full order.

## Reproducibility check

All 28 stage 3 study clips were rebuilt with this repository's code (`scene_state.py` -> `replab.py` -> `kg.py`)
and compared with the original outputs: 392 files (kg.json, R1-R10, Cypher, scene state), 0 differences.

## License

MIT (see `LICENSE`). vis-network is distributed under its own Apache-2.0 / MIT licence.
