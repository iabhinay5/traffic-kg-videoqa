"""
rv26 — explanatory figure of one clip's STSG: (a) the clip frame with the tracks, zone lines and regions
the graph uses, (b) a readable subgraph, (c) the event timeline, (d) what the VLM receives.
Inputs: a folder with clip.mp4, graph.json, perception.json, camera.json (copied from the server).
Use a dev clip, never one in the fact audit.

  python scripts/stage2/rv26_kg_figure.py --src server_outputs/kgfig_src/kgfig --out stsg_example.png
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from stsg.graph import load_graph
from stsg.config import SET_BUILDING_ROI

TRACK_COL = plt.cm.tab10.colors
NODE_STYLE = {  # ntype -> (face, edge)
    "Clip": ("#e8e8e8", "#555"), "StaticEntity": ("#d9ead3", "#38761d"), "SceneCondition": ("#fff2cc", "#bf9000"),
    "Knowledge": ("#ead1dc", "#741b47"), "Layout": ("#d0e0e3", "#134f5c"), "Zone": ("#cfe2f3", "#0b5394"),
    "Track": ("#fce5cd", "#b45f06"), "Event": ("#ffffff", "#b45f06"), "Aggregate": ("#f4cccc", "#990000"),
    "TimeAnchor": ("#eeeeee", "#666"),
}
MARKING_ROI = (0.3, 0.55, 0.7, 0.85)


def frame_at(video, t):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, fr = cap.read()
    cap.release()
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)


def panel_frame(ax, src, per, geo, t_frame):
    img = frame_at(src / "clip.mp4", t_frame)
    h, w = img.shape[:2]
    ax.imshow(img)
    x0, x1 = geo["road_x"][0] * w, geo["road_x"][1] * w
    for name, lo, _ in geo["depth"]:
        if name != "background":
            c = {"midground": "#ffd400", "foreground": "#ff2a2a"}[name]
            ax.plot([0, w], [lo * h] * 2, color=c, lw=1.6)
            ax.text(8, lo * h - 8, f"{name} starts", color=c, fontsize=7.5, fontweight="bold",
                    bbox=dict(fc="black", alpha=.45, lw=0, pad=1.5))
    for name, lo, _ in geo["lateral"]:
        if name != "left":
            ax.plot([lo * w] * 2, [geo["road_far_y"] * h, h], color="#00e5ff", lw=1.3, ls="--")
    ax.text(geo["lateral"][1][1] * w + 6, h - 12, "centre band", color="#00e5ff", fontsize=7.5,
            bbox=dict(fc="black", alpha=.45, lw=0, pad=1.5))
    fx = SET_BUILDING_ROI.get(per["set"], SET_BUILDING_ROI["default"])
    for (a, b, c, d), col, lab in [(fx, "#ff00ff", "facade region"), (MARKING_ROI, "#39ff14", "marked area")]:
        ax.add_patch(Rectangle((a * w, b * h), (c - a) * w, (d - b) * h, fill=False, ec=col, lw=1.3, ls=":"))
        ax.text(a * w + 4, b * h + 16, lab, color=col, fontsize=7.5, bbox=dict(fc="black", alpha=.45, lw=0, pad=1.5))
    placed = []
    for tid, tr in per["tracks"].items():
        pts = [((o[1] + o[3]) / 2 * w, o[4] * h) for o in tr["obs"]]
        col = TRACK_COL[(int(tid) - 1) % 10]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=col, lw=2.2, alpha=.95)
        ax.scatter(xs, ys, color=col, s=7, zorder=3)
        if len(pts) > 1:
            ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
        lx, ly = min(pts, key=lambda p: p[1])
        while any(abs(lx - a) < 45 and abs(ly - b) < 30 for a, b in placed):
            lx += 48
        placed.append((lx, ly))
        ax.text(lx, ly - 14, f"T{tid}", color="white", fontsize=8, fontweight="bold", ha="center",
                bbox=dict(fc=col, lw=0, pad=1.2, alpha=.95))
    ax.set_xlim(0, w)
    ax.set_ylim(h, h * 0.25)        # crop the sky
    ax.axis("off")
    ax.set_title(f"(a) Clip {per['set']} / {Path(per['video']).stem.replace('_blurred', '')}, frame at "
                 f"{t_frame:.1f} s: vehicle paths (wheel point, 5 fps) and the regions the graph uses",
                 fontsize=10, loc="left")


def node(ax, xy, text, ntype, fs=7.5, w=None):
    fc, ec = NODE_STYLE[ntype]
    ax.text(*xy, text, ha="center", va="center", fontsize=fs, zorder=3,
            bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec=ec, lw=1.2))


def edge(ax, a, b, label, col="#444", rad=0.0, fs=6.5, lpos=0.5, ls="-"):
    ax.annotate("", xy=b, xytext=a, zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1, shrinkA=14, shrinkB=14,
                                connectionstyle=f"arc3,rad={rad}", ls=ls))
    mx, my = a[0] + (b[0] - a[0]) * lpos, a[1] + (b[1] - a[1]) * lpos
    ax.text(mx, my, label, fontsize=fs, color=col, ha="center", va="center", zorder=4, style="italic",
            bbox=dict(fc="white", ec="none", pad=0.5, alpha=.9))


def panel_graph(ax, G):
    at = lambda n: dict(G.nodes[n].get("attrs", []))
    P = {"clip": (0.50, 0.96),
         "vegetation": (0.08, 0.79), "facade": (0.29, 0.79), "road_marking": (0.50, 0.79), "illum": (0.71, 0.79),
         "agg": (0.92, 0.79), "kb": (0.33, 0.60), "marked": (0.66, 0.60),
         "centre": (0.66, 0.40), "bg": (0.93, 0.50), "mid": (0.93, 0.31), "fg": (0.93, 0.12),
         "t2": (0.08, 0.36), "t3": (0.08, 0.08), "e5": (0.40, 0.40), "e4": (0.38, 0.27), "e9": (0.38, 0.08)}
    node(ax, P["clip"], f"Clip  ({G.nodes['clip'].get('attrs', [['', '']])[0][1]} s)", "Clip")
    node(ax, P["facade"], f"facade\ncolour: {at('facade')['has_colour']}", "StaticEntity")
    node(ax, P["road_marking"], f"road marking\n{at('road_marking')['marking_type']}", "StaticEntity")
    node(ax, P["vegetation"], "vegetation\nnot near road centre", "StaticEntity")
    il = at("scene:illumination")
    node(ax, P["illum"], f"illumination\n{il['time_of_day']}, glare {il['glare_level']}", "SceneCondition")
    node(ax, P["kb"], "knowledge: MUTCD 3B.17\n'Do Not Block' marking:\nnever stop inside it", "Knowledge")
    node(ax, P["marked"], "marked area", "Layout")
    node(ax, P["agg"], f"aggregate\nvehicles seen: {at('agg:count:vehicle')['distinct_count']}\n"
                       f"max at once in\nforeground: {at('agg:max_in:foreground')['max_simultaneous_vehicles']}",
         "Aggregate")
    for k, z in [("bg", "background"), ("mid", "midground"), ("fg", "foreground"), ("centre", "centre lane")]:
        node(ax, P[k], f"zone:\n{z}", "Zone")
    node(ax, P["t2"], "track 2\n(vehicle, 0–3.1 s)", "Track")
    node(ax, P["t3"], "track 3\n(vehicle, 1.4–3.3 s)", "Track")
    node(ax, P["e5"], "event: approaches camera\n0.0–3.1 s", "Event")
    node(ax, P["e4"], "event: enters\n@ 2.28 s, left lane", "Event")
    node(ax, P["e9"], "event: enters\n@ 2.69 s, centre lane", "Event")

    edge(ax, P["clip"], P["vegetation"], "has_part", lpos=.55)
    edge(ax, P["clip"], P["facade"], "has_part", lpos=.55)
    edge(ax, P["clip"], P["road_marking"], "has_part", lpos=.55)
    edge(ax, P["clip"], P["illum"], "has_condition", lpos=.55)
    edge(ax, P["clip"], P["agg"], "has_aggregate", lpos=.55)
    edge(ax, P["road_marking"], P["kb"], "instance_of", col="#741b47")
    edge(ax, P["road_marking"], P["marked"], "painted_on")
    edge(ax, P["marked"], P["centre"], "part_of")
    edge(ax, P["fg"], P["mid"], "nearer_to_\ncamera_than", col="#0b5394")
    edge(ax, P["mid"], P["bg"], "nearer_to_\ncamera_than", col="#0b5394")
    edge(ax, P["t2"], P["e5"], "performs", col="#b45f06")
    edge(ax, P["t2"], P["e4"], "performs", col="#b45f06")
    edge(ax, P["t3"], P["e9"], "performs", col="#b45f06")
    edge(ax, P["e4"], P["fg"], "in_zone", col="#0b5394", lpos=.6)
    edge(ax, P["e9"], P["fg"], "in_zone", col="#0b5394", lpos=.6)
    edge(ax, P["e4"], P["e9"], "before", col="#666")
    edge(ax, P["t2"], P["t3"], "near  1.4–2.3 s\narrives_before\n2.3–2.7 s", col="#b45f06")
    edge(ax, P["t2"], P["marked"], "passes_over  0–1.9 s", col="#134f5c", lpos=.72)
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(-0.04, 1.02)
    ax.axis("off")
    n_ev = sum(d["ntype"] == "Event" for _, d in G.nodes(data=True))
    ax.set_title(f"(b) Part of the graph (full graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
                 f"8 tracks, {n_ev} events)", fontsize=10, loc="left")


def panel_timeline(ax, G, per):
    ev = [(d["agent"], d["kind"], d["t"], d.get("t_end"),
           [v for _, v, k in G.out_edges(n, keys=True) if k == "in_zone"]) for n, d in G.nodes(data=True)
          if d["ntype"] == "Event"]
    tids = sorted(per["tracks"], key=int)
    for i, tid in enumerate(tids):
        y = len(tids) - i
        col = TRACK_COL[(int(tid) - 1) % 10]
        ts = [o[0] for o in per["tracks"][tid]["obs"]]
        ax.plot([ts[0], ts[-1]], [y, y], color=col, lw=6, alpha=.25, solid_capstyle="round")
        for agent, kind, t, te, z in ev:
            if agent != f"track:{tid}":
                continue
            if kind in ("approaches_camera", "moves_away"):
                ax.annotate("", xy=(te, y + .28), xytext=(t, y + .28),
                            arrowprops=dict(arrowstyle="-|>", color="#2e7d32" if kind[0] == "a" else "#777", lw=1.4))
                ap = kind[0] == "a"
                ax.text(te + .12 if ap else t - .12, y + .28, "approaches camera" if ap else "moves away",
                        fontsize=6.5, ha="left" if ap else "right", va="center", color="#2e7d32" if ap else "#777")
            else:
                zone = z[0].split(":")[1] if z else ""
                mk, mc = {"appears": ("o", "white"), "exits_view": ("X", "black")}.get(kind, ("v", None))
                if kind == "enters":
                    mc = {"midground": "#ffd400", "foreground": "#ff2a2a", "background": "#9e9e9e"}[zone]
                ax.scatter([t], [y], marker=mk, s=60, color=mc, ec="black", lw=.8, zorder=3)
                if kind == "enters":
                    ax.text(t, y - .38, f"{zone[:4]}. {t:.1f}s", fontsize=6, ha="center")
        ax.text(-0.15, y, f"T{tid}", color="white", fontsize=8, fontweight="bold", ha="right", va="center",
                bbox=dict(fc=col, lw=0, pad=1.2))
    for t, lab in [(5.0, "halfway"), (7.0, "last 3 s")]:
        ax.axvline(t, color="#888", ls=":", lw=1)
        ax.text(t, len(tids) + .75, lab, fontsize=7, ha="center", color="#555")
    ax.set_xlim(-0.6, 10.1)
    ax.set_ylim(0.3, len(tids) + 1)
    ax.set_yticks([])
    ax.set_xlabel("time (s)", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    leg = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="appears"),
           plt.Line2D([], [], marker="v", ls="", mfc="#ffd400", mec="black", label="enters midground"),
           plt.Line2D([], [], marker="v", ls="", mfc="#ff2a2a", mec="black", label="enters foreground"),
           plt.Line2D([], [], marker="v", ls="", mfc="#9e9e9e", mec="black", label="enters background"),
           plt.Line2D([], [], marker="X", ls="", mfc="black", mec="black", label="leaves view")]
    ax.legend(handles=leg, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5, frameon=False)
    ax.set_title("(c) Events over time (Event nodes; the order gives the before / arrives_before edges)",
                 fontsize=10, loc="left")


def panel_text(ax):
    ax.axis("off")
    ax.set_title("(d) What the VLM receives (retrieved part, as text)", fontsize=10, loc="left")
    txt = ("Q: What colour is the building facade?\n"
           "  (facade, has_colour, olive-gray)\n"
           "  (facade, located_on_side, right)\n\n"
           "Q: Does any vehicle stop during the clip?\n"
           "  (any vehicle, stops, -, t=0-10s; none observed)\n"
           "  (vehicle#2, approaches_camera, camera, t=0-3.1s)\n"
           "  (vehicle#2, enters, foreground, t=2.28s; lane=left)\n"
           "  ... 18 more event triples\n\n"
           "Q: How many vehicles reach the foreground?\n"
           "  (vehicle#2, enters, foreground, t=2.28s)\n"
           "  (vehicle#3, enters, foreground, t=2.69s)\n"
           "  (vehicle#4, enters, foreground, t=4.76s)\n"
           "  (count:vehicle, distinct_count, 8) ...")
    ax.text(0.0, 0.98, txt, family="monospace", fontsize=7.2, va="top", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.6", fc="#f7f7f7", ec="#bbb"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="stsg_example.png")
    ap.add_argument("--t_frame", type=float, default=2.5)
    args = ap.parse_args()
    src = Path(args.src)
    G = load_graph(src / "graph.json")
    per = json.load(open(src / "perception.json"))
    geo = json.load(open(src / "camera.json"))["geometry"]

    fig = plt.figure(figsize=(18, 11))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=.05)
    left = outer[0].subgridspec(2, 1, height_ratios=[1, 1.15], hspace=.18)
    right = outer[1].subgridspec(2, 1, height_ratios=[1.75, 1], hspace=.08)
    panel_frame(fig.add_subplot(left[0]), src, per, geo, args.t_frame)
    panel_timeline(fig.add_subplot(left[1]), G, per)
    panel_graph(fig.add_subplot(right[0]), G)
    panel_text(fig.add_subplot(right[1]))
    fig.suptitle("Spatio-temporal scene graph (STSG) of one 10-second clip, built without an object detector "
                 "(pixel-motion tracks + camera calibration)", fontsize=12.5, fontweight="bold", y=.94)
    fig.savefig(args.out, dpi=170, bbox_inches="tight", facecolor="white")
    print("->", args.out)


if __name__ == "__main__":
    main()
