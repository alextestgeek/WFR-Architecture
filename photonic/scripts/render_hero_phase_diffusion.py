#!/usr/bin/env python3
"""Hero figure: RMS phase error of a free-running optical carrier versus storage time.

sigma(t) = sqrt(2*pi*dnu*t) for a Lorentzian linewidth dnu (white frequency noise only).
Curves use only linewidths that are cited in docs/sources.md (see phasemath.LINEWIDTH_CLASSES).
Output: docs/assets/hero_phase_diffusion.png and .svg
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from phasemath import LINEWIDTH_CLASSES, dnu_max, sigma, t_cross  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "assets")
BG, FG, MUTED = "#0d1117", "#e6edf3", "#9da7b3"
COLORS = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7"]  # Okabe-Ito, colour-blind safe


def fmt_time(t):
    for scale, unit in ((1.0, "s"), (1e-3, "ms"), (1e-6, "\u00b5s"), (1e-9, "ns")):
        if t >= scale:
            return f"{t / scale:.3g} {unit}"
    return f"{t:.3g} s"


def fmt_hz(f):
    if f >= 1e6:
        return f"{f / 1e6:g} MHz"
    if f >= 1e3:
        return f"{f / 1e3:g} kHz"
    if f >= 1:
        return f"{f:g} Hz"
    return f"{f * 1e3:g} mHz"


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path"})
    fig, ax = plt.subplots(figsize=(12, 6.8), dpi=160)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    t = np.logspace(-9, 2, 600)
    ymin, ymax = 3e-6, 1e2

    # windows
    ax.axvspan(1e-9, 1e-6, color="#56B4E9", alpha=0.10, lw=0)
    ax.axvspan(1e-3, 1e2, color="#E69F00", alpha=0.08, lw=0)
    ax.text(3.2e-8, ymax * 0.55, "compute window\n(ns \u2013 \u00b5s)", color="#9fd3f2", ha="center", va="top", fontsize=12.5, weight="bold")
    ax.text(1.0e-2, 1.6e-3, "memory window\n(ms and longer)", color="#f2c46d", ha="center", va="center", fontsize=12.5, weight="bold")

    # tolerance lines
    ax.axhline(1.0, color=FG, ls="--", lw=1.3)
    ax.text(1.15e-9, 1.12, "1 rad tolerance", color=FG, fontsize=10.5, va="bottom")
    ax.axhline(0.1, color=MUTED, ls=(0, (3, 3)), lw=1.0)
    ax.text(1.6e-2, 0.112, "0.1 rad", color=MUTED, fontsize=10, va="bottom", ha="center")

    # required linewidth for 1 rad at 1 ms
    need = dnu_max(1.0, 1e-3)
    ax.plot(t, [sigma(need, x) for x in t], color=FG, lw=1.4, ls=":")
    ax.plot([1e-3], [1.0], marker="*", ms=15, color="#F0E442", mec=BG, zorder=6)
    ax.annotate(f"Target: 1 rad after 1 ms\nneeds \u0394\u03bd \u2264 {need:.0f} Hz", xy=(1e-3, 1.0), xytext=(1.5e-4, 0.022),
                color="#F0E442", fontsize=10.5, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.3", fc=BG, ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color="#F0E442", lw=1.0, shrinkA=2, shrinkB=6))
    ax.text(2.2e-1, sigma(need, 2.2e-1) * 0.55, f"\u0394\u03bd = {need:.0f} Hz", color=FG, fontsize=9.5, rotation=14, ha="center", va="top")

    # curves
    offsets = [(-0.15, 2.8), (0.0, 0.34), (0.0, 2.8), (0.0, 0.34)]
    rows = []
    for (key, label, dnu, ref, note), col, off in zip(LINEWIDTH_CLASSES, COLORS, offsets):
        y = np.array([sigma(dnu, x) for x in t])
        ax.plot(t, y, color=col, lw=2.6, label=f"{label}: {fmt_hz(dnu)}", zorder=4)
        tc = t_cross(dnu, 1.0)
        rows.append((key, label, dnu, ref, tc))
        if tc <= 1e2:
            ax.plot([tc], [1.0], marker="o", ms=9, color=col, mec=BG, mew=1.5, zorder=7)
            ax.annotate(fmt_time(tc), xy=(tc, 1.0), xytext=(tc * (0.72 if off[1] > 1 else 0.62), 1.0 * off[1] * (1.0 if off[1] > 1 else 1.0)),
                        color=col, fontsize=11, weight="bold", ha="right", va="center")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-9, 1e2)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("storage time t", color=FG, fontsize=12.5)
    ax.set_ylabel("RMS phase error \u03c3(t)  [rad]", color=FG, fontsize=12.5)
    ticks = [1e-9, 1e-6, 1e-3, 1, 1e2]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["1 ns", "1 \u00b5s", "1 ms", "1 s", "100 s"])
    ax.tick_params(colors=FG, labelsize=11)
    for s in ax.spines.values():
        s.set_color("#30363d")
    ax.grid(True, which="major", color="#21262d", lw=0.8)
    leg = ax.legend(loc="lower right", fontsize=10, frameon=True, facecolor="#161b22", edgecolor="#30363d", labelcolor=FG,
                    title="Linewidth class (white-noise lower bound)", title_fontsize=10)
    leg.get_title().set_color(MUTED)

    fig.suptitle("Phase stays usable for computing, not for storage", color=FG, fontsize=18, weight="bold", x=0.075, ha="left", y=0.975)
    fig.text(0.075, 0.915, "RMS phase error of a free-running optical carrier, \u03c3(t) = \u221a(2\u03c0\u00b7\u0394\u03bd\u00b7t). "
             "Dots mark where each curve reaches 1 rad.", color=MUTED, fontsize=10.5, ha="left")
    fig.text(0.075, 0.032, "Assumes white frequency noise (Lorentzian linewidth). 1/f and thermo-refractive noise make real curves worse at long times.",
             color=MUTED, fontsize=9, ha="left")
    fig.text(0.075, 0.011, "Linewidth sources: docs/sources.md. Derivation and assumptions: docs/theory.md.", color=MUTED, fontsize=9, ha="left")
    fig.subplots_adjust(left=0.075, right=0.965, top=0.885, bottom=0.135)

    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "hero_phase_diffusion.png"), facecolor=BG)
    fig.savefig(os.path.join(OUT, "hero_phase_diffusion.svg"), facecolor=BG)
    for key, label, dnu, ref, tc in rows:
        print(f"{key:12s} dnu={dnu:<10g} Hz  t(1 rad)={tc:.4g} s  [{ref}]")


if __name__ == "__main__":
    main()
