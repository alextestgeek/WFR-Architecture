#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Generate the README hero figure from the repository code.

Left: phase portrait of encoder channels 0 and 1.
Right: causal RC and mean absolute resonance versus position.

This is a software simulation, not optical hardware.
An untrained network can show mean absolute resonance near 0.
"""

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

from wfr.core import WFRNetwork

SEED = 42
DEVICE = torch.device("cpu")
OUTPUT_PATH = repo_root / "docs" / "assets" / "hero_attractor.png"


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    # Create WFR network with fixed configuration
    net = WFRNetwork(
        num_phases=16,
        num_fractal_levels=6,
        num_resonance_layers=4,
        layer_frequencies=[1.0, 1.8, 3.0, 5.0],
        layer_thresholds=[0.20, 0.25, 0.30, 0.40],
        homeostatic_enabled=False,
    ).to(DEVICE)
    net.eval()
    
    # Generate evolving sequence: short warmup then longer pattern
    seq_len = 256
    positions = torch.arange(seq_len, device=DEVICE, dtype=torch.long).unsqueeze(0)
    
    # Forward pass
    with torch.no_grad():
        result = net(positions)
    
    # Extract dynamics: resonance per layer and global RC over time
    layer_resonances = result["layer_resonances"]  # list of [1, seq_len]
    rc_values = []
    
    # Compute RC at each position (causal: use phases[:, :t+1])
    phases = result["phases"]  # [1, seq_len, num_phases]
    for t in range(1, seq_len + 1):
        phase_window = phases[0, :t, :]  # [t, num_phases]
        complex_phases = torch.exp(1j * phase_window)
        mean_vector = complex_phases.mean(dim=0)  # [num_phases]
        coherence = torch.abs(mean_vector).mean()
        rc_values.append(coherence.item())
    
    rc_values = np.array(rc_values)
    
    # Aggregate resonance: mean absolute resonance across layers
    resonance_values = []
    for t in range(seq_len):
        res_t = sum(torch.abs(lr[0, t]) for lr in layer_resonances) / len(layer_resonances)
        resonance_values.append(res_t.item())
    resonance_values = np.array(resonance_values)
    
    # Phase portrait of two encoder channels, plus the measured scalars.
    # Mean |resonance| can sit near zero for this untrained configuration;
    # the portrait is the phases themselves, not a fitted attractor.
    phase_np = phases[0].detach().cpu().numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = np.linspace(0, 1, seq_len)
    scatter = ax1.scatter(
        phase_np[:, 0], phase_np[:, 1],
        c=colors, cmap='viridis', s=12, alpha=0.75, edgecolors='none'
    )
    ax1.set_xlabel('Phase channel 0 (radians)', fontsize=12)
    ax1.set_ylabel('Phase channel 1 (radians)', fontsize=12)
    ax1.set_title('Encoder phase portrait', fontsize=14, fontweight='bold')
    ax1.set_xlim(0, 2 * np.pi)
    ax1.set_ylim(0, 2 * np.pi)
    ax1.set_aspect('equal', adjustable='box')
    ax1.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax1, label='Position (normalized)')
    ax1.plot(phase_np[0, 0], phase_np[0, 1], 'go', markersize=8, label='Start')
    ax1.plot(phase_np[-1, 0], phase_np[-1, 1], 'rs', markersize=8, label='End')
    ax1.legend(loc='best')

    ax2.plot(rc_values, label='Causal phase coherence (RC)', linewidth=1.5, alpha=0.8)
    ax2.plot(resonance_values, label='Mean |resonance|', linewidth=1.5, alpha=0.8)
    ax2.set_xlabel('Position', fontsize=12)
    ax2.set_ylabel('Amplitude', fontsize=12)
    ax2.set_title('Measured RC and mean |resonance|', fontsize=14, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches='tight')
    print(f"Saved hero visual to: {OUTPUT_PATH}")
    print(f"Final RC: {rc_values[-1]:.4f}, Final resonance: {resonance_values[-1]:.4f}")


if __name__ == "__main__":
    main()
