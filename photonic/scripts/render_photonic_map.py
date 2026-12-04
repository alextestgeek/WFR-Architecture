#!/usr/bin/env python3
"""Render the research map (divergent candidates -> screening -> convergent synthesis) from data/photonic_map.json.

Output: docs/map.png and docs/map.svg. Layout is top-to-bottom: one central question, three lines of candidate ideas
(wide), fundamental limits, three syntheses, one working hypothesis (narrow). Colour = status; dashed outline = exotic tier;
the S1/S2/S3 tag on a chip shows which synthesis it feeds.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "photonic_map.json")
OUT = os.path.join(HERE, "..", "docs")
BG, FG, MUTED = "#0d1117", "#e6edf3", "#9da7b3"
FILL = {"alive": "#56B4E9", "check": "#F0E442", "theory": "#CC79A7", "tech": "#3EE0A0", "pruned": "#3b424b", "limit": "#D55E00"}
TEXT = {"alive": BG, "check": BG, "theory": BG, "tech": BG, "pruned": "#c9d1d9", "limit": "#ffffff"}
ORDER = ["alive", "tech", "check", "theory", "pruned"]
LEGEND = [("alive", "alive"), ("tech", "waiting for technology"), ("check", "needs check"), ("theory", "needs new theory"),
          ("pruned", "pruned (see map.md)"), ("limit", "fundamental limit")]
W = 1400
PX = 0.72  # px -> pt at dpi 100


def box(ax, x, y, w, h, fill, text, tcolor, fs=19, dashed=False, tag=None, weight="normal", ec=None, lw=1.2, align="left"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=7", fc=fill, ec=ec or fill, lw=lw,
                       ls=(0, (4, 3)) if dashed else "-", zorder=3)
    if dashed:
        p.set_edgecolor("#ffffff")
        p.set_linewidth(2.0)
    ax.add_patch(p)
    tx = x + 12 if align == "left" else x + w / 2
    ax.text(tx, y + h / 2 + 1, text, color=tcolor, fontsize=fs * PX, va="center", ha=align, zorder=4, weight=weight)
    if tag:
        ax.text(x + w - 10, y + h / 2 + 1, tag, color=tcolor, fontsize=(fs - 5) * PX, va="center", ha="right", zorder=4, alpha=0.8, weight="bold")


def arrow(ax, x, y0, y1):
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6, shrinkA=0, shrinkB=0), zorder=2)


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    nodes = {n["id"]: n for n in d["nodes"]}
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path"})
    H = 1695
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.text(40, 38, "Research map: can the phase of light carry information for AI?", color=FG, fontsize=27 * PX, weight="bold", va="center")
    ax.text(40, 74, "Divergent candidate ideas \u2192 screening (status colours) \u2192 convergent synthesis. Details: map.md", color=MUTED, fontsize=16 * PX, va="center")

    y = 110
    qw = 760
    box(ax, (W - qw) / 2, y, qw, 58, "#161b22", "Can the phase of light carry information for AI?", FG, fs=20, ec="#6e7681", weight="bold", align="center")
    arrow(ax, W / 2, y + 58, y + 98)
    y += 100

    bands = [("L1", "compute"), ("L2", "memory"), ("L3", "noise")]
    cw, gap, ch, pitch = 420, 30, 40, 50
    # limits (apply to every line)
    ax.text(40, y + 12, "Fundamental limits (apply to every line)", color=MUTED, fontsize=17 * PX, weight="bold", va="center")
    y += 30
    for i, n in enumerate([n for n in d["nodes"] if n["line"] == "limits"]):
        box(ax, 40 + i * (cw + gap), y, cw, ch, FILL["limit"], n["short"].replace("Limit: ", ""), TEXT["limit"], fs=18)
    y += ch + 24
    for lid, line in bands:
        ln = nodes[lid]
        box(ax, 40, y, 1320, 46, FILL[ln["status"]], f"{ln['title']}  \u2014  line status: {ln['status_label']}", TEXT[ln["status"]], fs=20, weight="bold")
        y += 56
        items = [n for n in d["nodes"] if n["line"] == line]
        items.sort(key=lambda n: ORDER.index(n["status"]))
        for i, n in enumerate(items):
            r, c = divmod(i, 3)
            box(ax, 40 + c * (cw + gap), y + r * pitch, cw, ch, FILL[n["status"]], n["short"], TEXT[n["status"]], fs=18,
                dashed=n.get("exotic", False), tag=n.get("feeds"))
        rows = (len(items) + 2) // 3
        y += rows * pitch + 18

    for cx in (250, 700, 1150):
        arrow(ax, cx, y - 10, y + 28)
    y += 36

    # syntheses
    sw = 420
    stitle = {"S1": "S1  Short computations in light", "S2": "S2  Long-lived state outside\n      the continuous phase", "S3": "S3  Noise-tolerant layers"}
    for i, s in enumerate(d["syntheses"]):
        box(ax, 40 + i * (sw + gap), y, sw, 78, "#161b22", stitle[s["id"]], FG, fs=18, ec="#E6EDF3", lw=1.8, weight="bold")
    y += 78
    for cx in (250, 700, 1150):
        arrow(ax, cx, y, y + 36)
    y += 38
    tw = 760
    box(ax, (W - tw) / 2, y, tw, 62, "#161b22", "Working hypothesis v0.1 (draft)", FG, fs=20, ec="#3EE0A0", lw=2.2, weight="bold", align="center")
    y += 90

    # legend
    ax.text(40, y, "Status", color=MUTED, fontsize=16 * PX, weight="bold", va="center")
    lx, ly = 40, y + 38
    for i, (k, lab) in enumerate(LEGEND):
        col, row = i % 3, i // 3
        box(ax, lx + col * 450, ly + row * 46, 30, 26, FILL[k], "", TEXT[k], fs=14)
        ax.text(lx + col * 450 + 42, ly + row * 46 + 14, lab, color=FG, fontsize=16 * PX, va="center")
    box(ax, lx, ly + 100, 30, 26, BG, "", FG, fs=14, dashed=True)
    ax.text(lx + 42, ly + 114, "dashed outline: exotic-physics tier", color=FG, fontsize=16 * PX, va="center")
    ax.text(lx + 450, ly + 114, "S1 / S2 / S3 tag: synthesis the idea feeds", color=FG, fontsize=16 * PX, va="center")
    ax.text(40, ly + 160, "Pruned = fundamental physics or math ban (one exception: the digital WFR core, no novelty). Immature technology = 'waiting for technology'.",
            color=MUTED, fontsize=14 * PX, va="center")

    fig.savefig(os.path.join(OUT, "map.png"), facecolor=BG)
    fig.savefig(os.path.join(OUT, "map.svg"), facecolor=BG)
    print("final y", y + 190, "of", H)


if __name__ == "__main__":
    main()
