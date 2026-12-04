#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Render the README figure from WavePhaseEncoder.

Left: fractal term versus position for several channels.
Right: the six fractal levels that sum into channel 0.

Power-of-two carriers are exact multiples of 2π in real arithmetic, so the
wrapped phase sits in a small arc around angle 0. This figure shows the
fractal term, which is the part that actually varies. It is not a learned
attractor and not an optical measurement.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from wfr.core import WavePhaseEncoder

SEED = 42
SEQ_LEN = 512
NUM_PHASES = 16
NUM_FRACTAL_LEVELS = 6
CHANNELS = (0, 3, 7, 11, 15)
COLORS = ("#7ee787", "#79c0ff", "#ffa657", "#d2a8ff", "#ff7b72", "#ffa198")
OUTPUT_PATH = repo_root / "docs" / "assets" / "hero_attractor.png"


def fractal_term(encoder: WavePhaseEncoder, positions: torch.Tensor) -> torch.Tensor:
    """Fractal term actually added in WavePhaseEncoder.forward, in radians."""
    with torch.no_grad():
        phases = encoder(positions)
        i = positions.unsqueeze(-1).double()
        freqs = encoder.base_freqs.view(1, 1, -1).double()
        base = torch.fmod(2 * math.pi * freqs * i, 2 * math.pi).float()
        delta = (phases - base + math.pi) % (2 * math.pi) - math.pi
    return delta


def style_axis(ax) -> None:
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#e6edf3", labelsize=10)
    ax.xaxis.label.set_color("#e6edf3")
    ax.yaxis.label.set_color("#e6edf3")
    ax.title.set_color("#e6edf3")
    for spine in ax.spines.values():
        spine.set_color("#8b949e")
    ax.grid(True, color="#8b949e", alpha=0.25, linewidth=0.6)


def level_terms(encoder: WavePhaseEncoder, positions: torch.Tensor, channel: int) -> np.ndarray:
    """Each fractal level's contribution on one channel, shape [levels, seq]."""
    i = positions.unsqueeze(-1).double()
    log_pos = torch.log2(i + 2).float().view(-1)
    freq = encoder.base_freqs[channel].float()
    rows = []
    with torch.no_grad():
        for level in range(encoder.num_fractal_levels):
            channel_shift = freq * 0.1
            term = encoder.alpha[level].float() * torch.sin(
                2 * math.pi * encoder.beta[level].float() * log_pos
                + encoder.gamma[level].float()
                + channel_shift
            )
            rows.append(term.cpu().numpy())
    return np.stack(rows, axis=0)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    encoder = WavePhaseEncoder(
        num_phases=NUM_PHASES,
        num_fractal_levels=NUM_FRACTAL_LEVELS,
        phase_lock_enabled=False,
    )
    encoder.eval()

    positions = torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0)
    delta = fractal_term(encoder, positions)[0].cpu().numpy()
    levels = level_terms(encoder, positions, channel=0)

    x = np.arange(SEQ_LEN)
    fig, (ax_phase, ax_levels) = plt.subplots(1, 2, figsize=(12.5, 5.4))
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle(
        "Multi-scale encoder phases",
        color="#e6edf3",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    for channel, color in zip(CHANNELS, COLORS):
        ax_phase.plot(
            x,
            delta[:, channel],
            color=color,
            linewidth=2.0,
            label=f"channel {channel}",
        )
    ax_phase.set_title("Fractal term vs position")
    ax_phase.set_xlabel("Position")
    ax_phase.set_ylabel("Fractal term (radians)")
    ax_phase.set_xlim(0, SEQ_LEN - 1)
    ax_phase.legend(
        loc="upper right",
        frameon=True,
        facecolor="#161b22",
        edgecolor="#8b949e",
        labelcolor="#e6edf3",
        fontsize=8,
    )
    style_axis(ax_phase)

    for level in range(levels.shape[0]):
        beta = float(encoder.beta[level].detach())
        ax_levels.plot(
            x,
            levels[level],
            color=COLORS[level],
            linewidth=2.0,
            label=f"level {level} (β={beta:.2f})",
        )
    ax_levels.set_title("Fractal levels, channel 0")
    ax_levels.set_xlabel("Position")
    ax_levels.set_ylabel("Level contribution (radians)")
    ax_levels.set_xlim(0, SEQ_LEN - 1)
    ax_levels.legend(
        loc="lower right",
        frameon=True,
        facecolor="#161b22",
        edgecolor="#8b949e",
        labelcolor="#e6edf3",
        fontsize=8,
    )
    style_axis(ax_levels)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"Saved {OUTPUT_PATH}")
    print(
        f"fractal term range [{delta.min():.4f}, {delta.max():.4f}] rad; "
        f"level-0 range [{levels.min():.4f}, {levels.max():.4f}] rad"
    )


if __name__ == "__main__":
    main()
