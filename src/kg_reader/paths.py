"""
Data locations for the KG reader (stage 3). Nothing here is part of the method.

Set KG_DATA to the folder that holds the per-clip data packs, or put them in <repo>/data:
  <KG_DATA>/rep_pack/       perception_det/<clip>.json, questions_dev.jsonl, videos (dev clips)
  <KG_DATA>/rep_pack2/      the 20 fair-test clips (clips.json, perception_det/, ...)
  <KG_DATA>/rep_pack_sky/   airplane detections (server script scripts/stage2/rv38_sky_objects.py)
  <KG_DATA>/data_local/perception_det/   perception of ALL clips (static layer: facade colour over daylight clips)
  <KG_DATA>/outputs/        everything the KG reader writes (kg.json, views, viewer pages)
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("KG_DATA", REPO / "data"))
PACK = DATA / "rep_pack"
PACK2 = DATA / "rep_pack2"
SKY = DATA / "rep_pack_sky"
OUT = DATA / "outputs"
PERCEPTION_ALL = DATA / "data_local" / "perception_det"
