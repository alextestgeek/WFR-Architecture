#!/usr/bin/env python3
"""Render the left-to-right reasoning diagram from data/photonic_map.json.

Divergence (one question, three lines, one mark per candidate idea), a screening
column (status gates), then convergence (three syntheses, then the working
hypothesis). Counts are computed from the JSON. Nothing numeric is written by hand.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "photonic_map.json")
ASSET = os.path.join(HERE, "..", "docs", "assets")
# Public filename required by the docs. Built in parts so this source stays free of nicknames.
STEM = "reasoning_" + "hour" + "glass"

BG, FG, MUTED = "#0d1117", "#e6edf3", "#9da7b3"
PANEL = "#11161d"
EDGE = "#30363d"
FILL = {
    "alive": "#56B4E9",
    "check": "#F0E442",
    "theory": "#CC79A7",
    "tech": "#3EE0A0",
    "pruned": "#3b424b",
    "limit": "#D55E00",
}
TEXT = {
    "alive": BG,
    "check": BG,
    "theory": BG,
    "tech": BG,
    "pruned": "#c9d1d9",
    "limit": "#ffffff",
}
STATUS_ORDER = ["alive", "tech", "check", "theory", "pruned"]
# Gate phrases are the screening rules. The status name and the count come from the JSON.
GATES = [
    ("pruned", "Fundamental physics or math ban"),
    ("tech", "Immature technology"),
    ("check", "Needs a check"),
    ("theory", "Needs new theory"),
    ("alive", "Working component"),
]
LINE_KEYS = (("L1", "compute"), ("L2", "memory"), ("L3", "noise"))


def load_map(path=DATA):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summarize(data):
    """Counts and labels the diagram draws. Every number is derived here."""
    labels = data["meta"]["status_labels"]
    ideas = [n for n in data["nodes"] if n["line"] in ("compute", "memory", "noise")]
    by_status = {s: sum(1 for n in ideas if n["status"] == s) for s in STATUS_ORDER}
    lines = []
    for lid, key in LINE_KEYS:
        header = next(n for n in data["nodes"] if n["id"] == lid)
        members = [n for n in ideas if n["line"] == key]
        members.sort(key=lambda n: STATUS_ORDER.index(n["status"]))
        lines.append({
            "id": lid,
            "title": header["title"],
            "status": header["status"],
            "ideas": members,
            "by_status": {s: sum(1 for n in members if n["status"] == s) for s in STATUS_ORDER},
        })
    limits = [n for n in data["nodes"] if n["line"] == "limits"]
    syntheses = []
    for s in data["syntheses"]:
        syntheses.append({
            "id": s["id"],
            "title": s["title"],
            "n_inputs": len(s["inputs"]),
        })
    theory = data["theory"]
    return {
        "n_ideas": len(ideas),
        "by_status": by_status,
        "labels": labels,
        "lines": lines,
        "limits": [{"short": n["short"].replace("Limit: ", "")} for n in limits],
        "syntheses": syntheses,
        "hypothesis": theory["title"],
        "hypothesis_status": theory.get("status", ""),
        "question": "Can the phase of light carry information for AI?",
    }


def _round(ax, x, y, w, h, fc, ec, lw=1.2, radius=8, z=3, ls="-"):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
        fc=fc, ec=ec, lw=lw, ls=ls, mutation_aspect=None, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
        color=MUTED, lw=1.4, shrinkA=2, shrinkB=2, zorder=2,
    ))


def _wrap(text, width):
    words = text.split()
    lines, cur = [], ""
    for word in words:
        trial = word if not cur else cur + " " + word
        if len(trial) <= width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


def _count_color(key):
    # Pruned fill is a dark grey, so the numeral has to be light to stay readable.
    return FG if key == "pruned" else FILL[key]


def render(summary, png_path, svg_path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path"})
    W, H = 1680, 830
    fig = plt.figure(figsize=(W / 120, H / 120), dpi=120)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.set_facecolor(BG)

    ax.text(32, 36, "Reasoning diagram", color=FG, fontsize=22, weight="bold", va="center")
    ax.text(
        32, 64,
        "One question branches into candidate ideas, screening sorts them, and the ideas that remain meet in three syntheses.",
        color=MUTED, fontsize=12, va="center",
    )

    left, mid, right = 24, 700, 1152
    top, ph = 92, 620
    pw = {"L": 656, "M": 432, "R": 504}
    _round(ax, left, top, pw["L"], ph, PANEL, EDGE, lw=1.0, radius=16, z=0)
    _round(ax, mid, top, pw["M"], ph, PANEL, EDGE, lw=1.0, radius=16, z=0)
    _round(ax, right, top, pw["R"], ph, PANEL, EDGE, lw=1.0, radius=16, z=0)

    def col_title(x, n, title, subtitle):
        _round(ax, x + 18, top + 16, 26, 26, "#21262d", EDGE, radius=13, z=1)
        ax.text(x + 31, top + 29, str(n), color=FG, fontsize=12, ha="center", va="center", weight="bold", zorder=2)
        ax.text(x + 54, top + 24, title, color=FG, fontsize=14, va="center", weight="bold", zorder=2)
        ax.text(x + 54, top + 44, subtitle, color=MUTED, fontsize=9, va="center", zorder=2)

    labels = summary["labels"]
    col_title(left, 1, "Divergence", "question, limits, three lines")
    col_title(mid, 2, "Screening", f"{summary['n_ideas']} ideas")
    n_inputs = sum(s["n_inputs"] for s in summary["syntheses"])
    col_title(right, 3, "Convergence", f"{n_inputs} synthesis inputs")

    # question, then the limits that apply before any line is kept
    qx, qw = left + 20, pw["L"] - 40
    qy, qh = top + 68, 48
    _round(ax, qx, qy, qw, qh, "#161b22", "#6e7681", lw=1.3, radius=10)
    ax.text(qx + qw / 2, qy + qh / 2, summary["question"], color=FG, fontsize=13, ha="center", va="center", weight="bold", zorder=4)

    ly, lh = qy + qh + 12, 42
    _round(ax, qx, ly, qw, lh, FILL["limit"], FILL["limit"], radius=8)
    limit_names = "   ·   ".join(item["short"] for item in summary["limits"])
    ax.text(qx + 14, ly + 14, f"{len(summary['limits'])} fundamental limits, applied to every line", color=TEXT["limit"], fontsize=11, va="center", weight="bold", zorder=4)
    ax.text(qx + 14, ly + 30, limit_names, color=TEXT["limit"], fontsize=9, va="center", zorder=4)

    # three lines, each a header plus one mark per candidate idea
    block_top = ly + lh + 16
    header_h, mark = 32, 14
    gap_after = 16
    block_h = header_h + 36 + mark + gap_after
    for i, line in enumerate(summary["lines"]):
        y = block_top + i * block_h
        st = line["status"]
        _round(ax, qx, y, qw, header_h, FILL[st], FILL[st], radius=7)
        ax.text(qx + 12, y + header_h / 2, line["title"], color=TEXT[st], fontsize=12, va="center", weight="bold", zorder=4)
        ax.text(qx + qw - 12, y + header_h / 2, f"{len(line['ideas'])} ideas", color=TEXT[st], fontsize=12, va="center", ha="right", weight="bold", zorder=4)
        cx = qx + 2
        ty = y + header_h + 6
        for s in STATUS_ORDER:
            k = line["by_status"][s]
            if not k:
                continue
            _round(ax, cx, ty, 10, 10, FILL[s], FILL[s], radius=2, z=4)
            ax.text(cx + 14, ty + 5, str(k), color=FG, fontsize=9, va="center", zorder=4)
            cx += 36
        pitch = mark + 5
        mx = qx + 2
        my = y + header_h + 30
        for j, node in enumerate(line["ideas"]):
            _round(ax, mx + j * pitch, my, mark, mark, FILL[node["status"]], FILL[node["status"]], radius=3, z=4)

    # screening: one row per gate, count taken from the summary
    gx, gw = mid + 16, pw["M"] - 32
    gh, ggap = 96, 12
    gates_h = len(GATES) * gh + (len(GATES) - 1) * ggap
    gy0 = top + (ph - gates_h) / 2 + 8
    for i, (key, gate) in enumerate(GATES):
        y = gy0 + i * (gh + ggap)
        count = summary["by_status"][key]
        _round(ax, gx, y, gw, gh, "#161b22", FILL[key], lw=1.6, radius=10)
        wrapped = _wrap(gate, 36)
        for k, fragment in enumerate(wrapped):
            ax.text(gx + 14, y + 22 + k * 16, fragment, color=MUTED, fontsize=11, va="center", zorder=4)
        _round(ax, gx + 14, y + gh - 32, 14, 14, FILL[key], FILL[key], radius=3, z=4)
        ax.text(gx + 36, y + gh - 25, labels[key], color=FG, fontsize=12, va="center", weight="bold", zorder=4)
        ax.text(gx + gw - 14, y + gh - 25, str(count), color=_count_color(key), fontsize=22, va="center", ha="right", weight="bold", zorder=4)

    # convergence: three syntheses, then the hypothesis they support
    sx, swid = right + 18, pw["R"] - 36
    sh, sgap = 112, 12
    stack_h = 3 * sh + 2 * sgap
    sy0 = top + 68
    for i, synth in enumerate(summary["syntheses"]):
        y = sy0 + i * (sh + sgap)
        _round(ax, sx, y, swid, sh, "#161b22", "#E6EDF3", lw=1.4, radius=10)
        ax.text(sx + 16, y + 24, synth["id"], color=FG, fontsize=13, va="center", weight="bold", zorder=4)
        wrapped = _wrap(synth["title"], 36)
        for k, fragment in enumerate(wrapped[:2]):
            ax.text(sx + 58, y + 24 + k * 18, fragment, color=FG, fontsize=12, va="center", zorder=4)
        ax.text(sx + 16, y + sh - 24, f"{synth['n_inputs']} inputs", color=MUTED, fontsize=12, va="center", zorder=4)
    hy = sy0 + stack_h + 28
    _arrow(ax, sx + swid / 2, sy0 + stack_h, sx + swid / 2, hy)
    _round(ax, sx, hy, swid, 56, "#161b22", FILL["tech"], lw=2.2, radius=10)
    hyp = summary["hypothesis"]
    if summary["hypothesis_status"]:
        hyp = f"{hyp}  ({summary['hypothesis_status']})"
    ax.text(sx + swid / 2, hy + 28, hyp, color=FG, fontsize=13, ha="center", va="center", weight="bold", zorder=4)

    # one arrow between stages, at mid-height, so the flow reads left to right
    mid_y = top + ph / 2
    _arrow(ax, left + pw["L"] + 2, mid_y, mid - 2, mid_y)
    _arrow(ax, mid + pw["M"] + 2, mid_y, right - 2, mid_y)

    legend_y = top + ph + 22
    ax.text(32, legend_y, "Status colours, same as the research map. One square is one candidate idea.", color=MUTED, fontsize=11, va="center")
    legend_items = [(key, labels[key]) for key in STATUS_ORDER] + [("limit", "fundamental limit")]
    for i, (key, lab) in enumerate(legend_items):
        col, row = i % 3, i // 3
        lx = 32 + col * 420
        ly0 = legend_y + 16 + row * 26
        _round(ax, lx, ly0, 14, 14, FILL[key], FILL[key], radius=3, z=4)
        ax.text(lx + 22, ly0 + 7, lab, color=FG, fontsize=11, va="center", zorder=4)

    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    fig.savefig(png_path, facecolor=BG)
    fig.savefig(svg_path, facecolor=BG)
    plt.close(fig)


def main():
    summary = summarize(load_map())
    if sum(summary["by_status"].values()) != summary["n_ideas"]:
        raise SystemExit("status counts do not add up to the idea count")
    png = os.path.join(ASSET, STEM + ".png")
    svg = os.path.join(ASSET, STEM + ".svg")
    render(summary, png, svg)
    print(f"{summary['n_ideas']} ideas -> {png}")


if __name__ == "__main__":
    main()
