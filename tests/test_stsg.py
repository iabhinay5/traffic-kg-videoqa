"""Unit tests for the STSG: motion tracker, graph builder, knowledge layer, retriever.
Run: python -m pytest tests/test_stsg.py -q   (from the repo root)"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from stsg.graph import build_stsg, save_graph, load_graph, graph_stats  # noqa: E402
from stsg.retrieve import retrieve, parse_time_window  # noqa: E402
from stsg.motion import track_motion  # noqa: E402
from stsg.knowledge import load_kb  # noqa: E402


def _track(cls, ts, bys, h0, h1, cx=0.5, w=0.06):
    hs = np.linspace(h0, h1, len(ts))
    return {"cls": cls, "obs": [[float(t), cx - w / 2, float(b - h), cx + w / 2, float(b), 0.01]
                                for t, b, h in zip(ts, bys, hs)]}


def synthetic_record():
    ts = np.round(np.arange(1.0, 8.01, 0.2), 2)
    ts2 = np.round(np.arange(2.0, 9.01, 0.2), 2)
    return {
        "set": "Set_26", "duration": 10.0, "n_sampled_frames": 50,
        "pixel": {"facade_colour": "sandy-beige", "facade_colour_family": "EARTH_TONE",
                  "glare_coverage": 0.25, "road_marking": "keep-clear box",
                  "mean_brightness": 150.0, "glare_fraction": 0.05, "road_specular_fraction": 0.01,
                  "vegetation_fraction": 0.12, "vegetation_centre_fraction": 0.08},
        "tracks": {
            # approaches from background to foreground in the centre lane, reaches fg at ~6s
            "1": _track("vehicle", ts, np.linspace(0.30, 0.95, len(ts)), 0.04, 0.15),
            # follows track 1 one second behind in the same lane
            "4": _track("vehicle", ts2, np.linspace(0.30, 0.95, len(ts2)), 0.04, 0.15),
            # stopped in the background the whole clip
            "2": _track("vehicle", np.round(np.arange(0, 10.0, 0.2), 2), np.full(50, 0.35), 0.04, 0.04, cx=0.2),
            # too short to keep
            "3": _track("person_or_cyclist", [2.0, 2.2], [0.5, 0.5], 0.1, 0.1),
        },
    }


def G(**kw):
    return build_stsg(synthetic_record(), **kw)


def test_structure(tmp_path):
    g = G()
    st = graph_stats(g)
    assert st["node_types"]["Track"] == 3            # short track dropped
    for rel in ("before", "performs", "arrives_before", "closer_to_camera_same_lane",
                "passes_over", "painted_on", "instance_of"):
        assert st["relations"].get(rel, 0) > 0, rel
    kinds = {d.get("kind") for _, d in g.nodes(data=True)}
    assert {"approaches_camera", "stops", "enters"} <= kinds
    p = tmp_path / "g.json"
    save_graph(g, p)
    assert graph_stats(load_graph(p)) == st


def test_knowledge_grounding_and_ablation():
    kb = load_kb()
    for shape, classes in kb["shape_to_classes"].items():
        assert all(c in kb["classes"] for c in classes), shape
    g = G()
    assert "kb:do_not_block_marking" in g          # keep-clear box -> MUTCD 3B.17
    assert "kb:grade_crossing_rxr_marking" not in g  # not grounded for this shape
    assert not any(d["ntype"] == "Knowledge" for _, d in G(use_knowledge=False).nodes(data=True))


def test_time_parsing():
    assert parse_time_window("in the last three seconds of the clip", 10) == (7.0, 10)
    assert parse_time_window("before 00:06, does only one car appear", 10) == (0.0, 6)
    assert parse_time_window("after 00:04 does a bus stop", 10) == (4, 10)
    assert parse_time_window("does a vehicle reach the foreground", 10) is None


def test_no_router_colour_question_has_no_dynamic_facts():
    # the failure mode the old router existed for: object facts diluting attribute answers
    r = retrieve(G(), "What colour is the tall building on the right side of the road?")
    assert r.triples and not r.dynamic
    assert all(t[0] in ("facade",) or t[1] == "located_on_side" for t in r.triples), r.text


def test_marking_function_uses_knowledge():
    r = retrieve(G(), "What function does the prominent box-style road marking serve near the rail crossing?")
    assert any(t[1] == "means" and "MUTCD 3B.17" in t[3] for t in r.triples), r.text
    r2 = retrieve(G(use_knowledge=False), "What function does the prominent box-style road marking serve?")
    assert not any(t[1] == "means" for t in r2.triples)


def test_er_foreground():
    r = retrieve(G(), "Does a vehicle reach the immediate foreground before the clip ends?")
    assert any(t[1] == "enters" and t[2] == "foreground" for t in r.triples), r.text


def test_er_negative_window():
    r = retrieve(G(), "Before 00:02, does a car reach the immediate foreground?")
    assert any("none observed" in t[3] for t in r.triples), r.text
    assert not any(t[1] == "enters" and t[2] == "foreground" and "none" not in t[3] for t in r.triples)


def test_rr_order_relations():
    r = retrieve(G(), "Which happened first: the first car entering the foreground or the second one?")
    assert any(t[1] == "arrives_before" for t in r.triples), r.text
    assert not any(t[1] == "arrives_before" for t in
                   retrieve(G(), "Which happened first: the first car entering the foreground or the second one?",
                            use_relations=False).triples)


def test_rr_halfway_order():
    r = retrieve(G(), "Which occurred first: a vehicle entering the foreground or the clip "
                      "reaching its halfway point (5 s)?")
    fg = [t for t in r.triples if t[1] == "enters" and t[2] == "foreground"]
    assert fg and float(fg[0][3].split("=")[1].split("s")[0]) > 5.0, r.text
    assert any(t[0] == "clip" and "halfway" in t[2] for t in r.triples)


def test_bu_surface_no_unvalidated_wetness_fact():
    # the wet/dry proxy was dropped on dev evidence: a wetness question gets no surface fact
    r = retrieve(G(), "Is the road surface wet from rain?")
    assert not any("wet" in t[2] or t[0] == "road_surface" for t in r.triples), r.text
    assert not r.dynamic


def test_closed_form_alternatives_and_stop_templates():
    from stsg.closed_form import is_closed_form, graph_answer
    assert not is_closed_form("Is it daytime or nighttime in the video?")
    assert not is_closed_form("Is the scene well lit or dark?")
    assert is_closed_form("Is it true that a train crosses in the video?")
    g = G()
    assert graph_answer(g, "Is there a visible bus stop in the video")[1] != "stops"
    assert graph_answer(g, "Is it correct to say all cars remain stationary throughout the video")[1] != "stops"
    assert graph_answer(g, "Does any vehicle stop during the clip?")[1] == "stops"
    # universal / sun-visibility questions are not existential templates
    assert graph_answer(g, "Have all cars entered the foreground?")[1] is None
    assert graph_answer(g, "Is it true that cars only enter the foreground?")[1] is None
    assert graph_answer(g, "Is the sun visible in this clip?")[1] != "daylight"
    assert graph_answer(g, "Is there a train that approaches the road?")[1] is None
    assert graph_answer(g, "Does any vehicle approach the camera?")[1] == "approach"
    assert graph_answer(g, "Did any car stop for the cyclist?")[1] is None


def test_ci_count():
    r = retrieve(G(), "Is it correct that exactly five cars occupy the lane under the camera at once?")
    assert any(t[1] == "max_simultaneous_vehicles" for t in r.triples), r.text


def test_absent_class_negative():
    r = retrieve(G(), "Is it true that a train crosses in the video?")
    assert any(t[1] == "detected_in_clip" and "none observed" in t[3] for t in r.triples), r.text


def test_router_ablation_still_restricts():
    r = retrieve(G(), "Does a vehicle reach the immediate foreground before the clip ends?", route="Atr")
    assert not any(t[1] == "enters" for t in r.triples)


def test_unlinked_abstains():
    assert retrieve(G(), "Is this a nice video?").text == ""


def test_departing_vehicle_does_not_reach_foreground():
    """A vehicle emerging at the bottom of the frame and driving away 'appears' in the
    foreground; it must not count as reaching it (the main dev error)."""
    from stsg.closed_form import graph_answer
    ts = np.round(np.arange(3.0, 6.61, 0.2), 2)
    rec = {"set": "Set_11", "duration": 10.0, "pixel": {},
           "tracks": {"1": _track("vehicle", ts, np.linspace(1.0, 0.72, len(ts)), 0.15, 0.05, cx=0.7)}}
    g = build_stsg(rec)
    kinds = {(d["kind"], d.get("zone")) for _, d in g.nodes(data=True) if d.get("ntype") == "Event"}
    assert ("appears", "foreground") in kinds and ("enters", "foreground") not in kinds
    assert ("moves_away", None) in kinds
    assert graph_answer(g, "Does a vehicle reach the immediate foreground before the clip ends?")[0] == -1


def test_approach_without_box_growth():
    """Boxes clipped at the bottom edge stop growing; moving down the frame is enough."""
    ts = np.round(np.arange(1.0, 4.01, 0.2), 2)
    rec = {"set": "Set_11", "duration": 10.0, "pixel": {},
           "tracks": {"1": _track("vehicle", ts, np.linspace(0.7, 1.0, len(ts)), 0.10, 0.10)}}
    assert any(d.get("kind") == "approaches_camera" for _, d in build_stsg(rec).nodes(data=True))


def test_calibration_and_stationary_agents():
    from stsg.calibrate import road_geometry, camera_background, stationary_agents
    rng = np.random.default_rng(1)
    # moving vehicles only ever seen between y=0.6 and 1.0, x between 0.35 and 0.85
    recs = [{"tracks": {str(i): _track("vehicle", np.arange(0, 3, 0.2),
                                       np.linspace(0.6, 1.0, 15), 0.03, 0.12, cx=float(rng.uniform(0.35, 0.85)))
                        for i in range(30)}}]
    geo = road_geometry(recs)
    assert 0.59 <= geo["road_far_y"] <= 0.63 and geo["road_x"][0] < 0.4 and geo["road_x"][1] > 0.8
    assert geo["depth"][0][2] > geo["road_far_y"]           # background band ends below the far road
    fg_start = geo["depth"][2][1]
    assert fg_start > 0.8                                   # foreground = nearest third of the measured road
    g = build_stsg({"set": "X", "duration": 10.0, "pixel": {}, "tracks": {}}, calib=geo)
    assert "zone:foreground" in g

    H, W = 360, 640
    base = rng.integers(70, 110, (H, W, 3), dtype=np.uint8)
    clips = [base.copy() for _ in range(9)]
    clips[0][280:320, 300:370] = (30, 30, 200)              # a car parked through clip 0 only
    cam = camera_background(clips)
    boxes = stationary_agents(clips[0], cam, road_far_y=0.6)
    assert len(boxes) == 1 and abs((boxes[0][0] + boxes[0][2]) / 2 - 335 / 640) < 0.03
    assert stationary_agents(clips[1], cam, road_far_y=0.6) == []
    dusk = (clips[0] // 2).astype(np.uint8)                  # lighting changed: the background no longer fits
    assert stationary_agents(dusk, cam, road_far_y=0.6) == []
    g2 = build_stsg({"set": "X", "duration": 10.0, "pixel": {}, "tracks": {}, "width": W, "height": H},
                    calib=geo, stationary=boxes)
    assert any(d.get("stationary") for _, d in g2.nodes(data=True))
    assert any(d.get("kind") == "stops" for _, d in g2.nodes(data=True))


def test_motion_tracker(tmp_path):
    """Two boxes on a textured static background: one moves down (approaches), one moves right."""
    H, W, n = 360, 640, 100
    rng = np.random.default_rng(0)
    bg = rng.integers(60, 120, (H, W, 3), dtype=np.uint8)
    p = str(tmp_path / "v.mp4")
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for k in range(n):
        f = bg.copy()
        y = 80 + int(220 * k / n)
        f[y:y + 40, 300:360] = (20, 20, 220)          # vehicle-shaped, moving toward the camera
        x = 50 + int(400 * k / n)
        f[150:200, x:x + 18] = (220, 220, 20)         # tall and narrow, moving sideways
        vw.write(f)
    vw.release()
    rec, bgm, _ = track_motion(p, sample_fps=5)
    long = [t for t in rec["tracks"].values() if len(t["obs"]) >= 10]
    assert len(long) == 2, {k: (v["cls"], len(v["obs"])) for k, v in rec["tracks"].items()}
    assert sorted(t["cls"] for t in long) == ["person_or_cyclist", "vehicle"]
    down = next(t for t in long if t["cls"] == "vehicle")["obs"]
    assert down[-1][4] - down[0][4] > 0.4                 # bottom edge moved toward the camera
    # the median background removes movers: along the red box's path the red channel stays at
    # the texture's level, not the box's 220 (pixel-exact comparison is unfair after lossy mp4)
    path = (slice(int(0.4 * 360), int(0.8 * 360)), slice(int(300 / 640 * bgm.shape[1]), int(360 / 640 * bgm.shape[1])))
    assert abs(bgm[path][:, :, 2].mean() - bg[150:290, 300:360, 2].mean()) < 15
