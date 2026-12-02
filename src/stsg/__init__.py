"""
STSG — Spatio-Temporal traffic Scene Graph for VideoQA (revision of KG-VideoQA).

Pipeline (all training-free except the question-type router):
  perception.py  pixels + YOLO/ByteTrack  -> per-clip perception record (JSON)
  graph.py       perception record        -> typed MultiDiGraph (nodes, relations, temporal edges)
  retrieve.py    graph + question         -> query-conditioned subgraph -> serialised triples
  router.py      question text            -> reasoning type (learned on the train split)

Every design constant lives in config.py so it can be frozen on the dev split
before the test sets are touched.
"""
