"""
Design constants for the STSG pipeline.

FREEZE RULE: these values may only be changed while looking at the dev split
(scripts/stage2/rv03_graph_check.py --split dev). Once test runs start, record the
git commit of this file in the results README and do not edit it again.
"""

# ── Perception ──────────────────────────────────────────────────────────────
SAMPLE_FPS = 5              # tracker sampling rate (frames per second of video)

# Detector-free motion tracking (motion.py). No neural detector anywhere in the pipeline.
MOTION_WIDTH = 640          # frames are downscaled to this width for motion analysis
BG_MAX_FRAMES = 50          # frames used for the whole-clip median background
FG_DIFF_THRESHOLD = 35      # max-channel |frame - background| to count as moving
GLARE_V = 245               # HSV value at/above which a pixel is sun-saturated (ignored)
MIN_BLOB_AREA = 0.0006      # min blob area as a fraction of the frame
TRACK_MIN_IOU = 0.1
TRACK_MAX_JUMP = 0.08       # max normalised centroid jump between samples without overlap
TRACK_MAX_MISSED = 2        # samples a track may go unmatched before it ends
PERSON_ASPECT = 1.4         # height/width (pixels) at/above which a small blob is a person or cyclist
LARGE_VEHICLE_AREA = 0.035  # median blob area (frame fraction) at/above which it is a bus/truck/train

# Coarse geometric classes produced by motion.classify_track
AGENT_CLASSES = {"vehicle", "large_vehicle", "person_or_cyclist"}
VEHICLE_CLASSES = {"vehicle", "large_vehicle"}

# Static facts (colour, marking, illumination) use a full-resolution whole-clip background
STATIC_FRAMES = 25          # full-resolution frames for the static-fact median background

# Per-set facade ROI (x1, y1, x2, y2), normalised. Same table as graphrag_eval_v3.py.
SET_BUILDING_ROI = {
    "Set_33": (0.75, 0.50, 1.0, 0.75),
    "default": (0.55, 0.28, 1.0, 0.62),
}

# ── Zones ───────────────────────────────────────────────────────────────────
# A track's position is the bottom-centre of its box (its ground-contact point).
# Depth bands split on the y coordinate, lateral bands on x. Per-set overrides
# can be added with the same keys.
ZONES = {
    "default": {
        "depth": [("background", 0.0, 0.45), ("midground", 0.45, 0.75), ("foreground", 0.75, 1.01)],
        "lateral": [("left", 0.0, 0.33), ("centre", 0.33, 0.67), ("right", 0.67, 1.01)],
    },
}
DEPTH_ORDER = ["background", "midground", "foreground"]   # far -> near camera

# Per-camera self-calibration (calibrate.py). ZONES above is only the fallback when a
# camera has too little moving traffic to calibrate from.
CALIB_QUANTILE = 0.02        # far end of the road / lateral extent = robust extremes of vehicle positions
CALIB_MIN_PATH = 0.10        # only tracks that move at least this far (normalised) describe the road
CALIB_MIN_POINTS = 50
DEPTH_FRACTIONS = (1 / 3, 2 / 3)   # midground / foreground start, as fractions of the measured road depth
STATIC_DIFF_THRESHOLD = 45   # |clip background - camera background| for a stationary vehicle
# The camera background only fits a clip when the view and the lighting match. If more than this
# fraction of the road region differs, the clip gets no stationary agents (dev: fixed daylight
# cameras Set_11/Set_14 max 0.086; Set_28, whose framing shifts and light goes sunset -> night,
# median 0.157).
STATIC_MAX_CHANGED = 0.10

# ── Track / event extraction ────────────────────────────────────────────────
MIN_TRACK_OBS = 3            # drop tracks seen in fewer sampled frames (~0.6 s at 5 fps)
ZONE_PERSIST = 2             # consecutive samples needed to count as "entered" a zone
APPROACH_DY = 0.10           # net downward move of the bottom edge (normalised) to count as approaching
STOP_SPEED = 0.01            # normalised displacement / s below which an agent is stopped
STOP_MIN_DURATION = 1.5      # seconds
EXIT_MARGIN = 0.5            # a track that ends this long before clip end has exited view
LAST_WINDOW_DEFAULT = 3.0    # "last few seconds" when the number is unstated

# ── v3 rules: detector perception only (records with "det_model"; v2 graphs are unchanged) ──
# Declared defaults were 0.25 / 0.25 / 1.0. rv03 --sweep_v3 (3x3x3, dev, 2026-11-10): 0.4 / 0.15 beat them
# by 0.033 mean balanced acc (> the pre-declared 0.02 margin), so adopted; ENTRY_PRIOR_S had no effect, kept.
PARKED_MAX_MOVE_H = 0.4      # parked: bottom-centre range < this x median box height over the whole track
STOP_SPEED_H = 0.15          # stopped: speed over a ~1 s window < this many box heights per second
STOP_WINDOW_S = 1.0
ENTRY_PRIOR_S = 1.0          # a zone entry needs the track seen at least this long before it

# ── Retrieval ───────────────────────────────────────────────────────────────
K_HOP = 2
TOP_K_TRIPLES = 14
TOP_K_RELATIONS = 6        # extra budget for agent-agent / agent-layout / knowledge relation triples
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_LINK_THRESHOLD = 0.45

# The main method uses NO router (route=None): every node type is eligible and
# relevance comes from question->graph entity linking alone. ROUTE_SCHEMA is used
# only by the learned-router ablation (stsg_router).
ROUTE_SCHEMA = {
    "Atr": {"StaticEntity", "Layout", "Knowledge"},
    "BU":  {"SceneCondition", "StaticEntity", "Zone", "Aggregate"},
    "ER":  {"Track", "Event", "Zone", "TimeAnchor", "Layout"},
    "RR":  {"Track", "Event", "Zone", "TimeAnchor", "Layout"},
    "CI":  {"Track", "Event", "Zone", "TimeAnchor", "Aggregate", "SceneCondition", "Layout"},
}
ALL_NODE_TYPES = {"Clip", "StaticEntity", "Layout", "Knowledge", "SceneCondition", "Zone",
                  "Track", "Event", "TimeAnchor", "Aggregate"}

# Reasoning-type weights from the UDVideoQA paper
QTYPE_WEIGHTS = {"BU": 1.0, "Atr": 1.2, "ER": 1.3, "RR": 1.3, "CI": 1.5}
QTYPES = ["BU", "Atr", "ER", "RR", "CI"]


def zones_for(set_name):
    return ZONES.get(set_name, ZONES["default"])
