# SPDX-License-Identifier: Apache-2.0
"""
Benchmark memory and timing with proper CUDA synchronization.
"""

import sys
import time
import torch
from wfr_lm import WFRLM
from wfr.core import WFRNetwork


def benchmark_memory_and_timing():
    """Benchmark activation memory and state memory separately."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    torch.manual_seed(46)
    
    core = WFRNetwork(
        num_phases=16,
        num_fractal_levels=6,
        num_resonance_layers=4,
        homeostatic_enabled=False,
    ).to(device)
    
    model = WFRLM(
        core_network=core,
        vocab_size=256,
        num_phases=16,
        readout_feat_dim=8,
    ).to(device)
    
    model.eval()
    
    # Count parameters (state memory)
    total_params = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"\nModel parameters: {total_params:,}")
    print(f"State memory: {param_bytes / 1024:.2f} KB ({param_bytes / (1024**2):.2f} MB)")
    
    # Test different sequence lengths
    for seq_len in [128, 512, 2048]:
        batch_size = 1
        tokens = torch.randint(0, 256, (batch_size, seq_len), device=device)
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
        
        # Warmup
        with torch.no_grad():
            _ = model(positions, tokens)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        
        # Timed run
        start_time = time.time()
        with torch.no_grad():
            out = model(positions, tokens)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        elapsed = time.time() - start_time
        
        if device.type == "cuda":
            peak_mem = torch.cuda.max_memory_allocated(device) / (1024**2)
            activation_mem = peak_mem - (param_bytes / (1024**2))
            print(f"\nSeq len {seq_len}:")
            print(f"  Time: {elapsed*1000:.2f} ms")
            print(f"  Peak memory: {peak_mem:.2f} MB")
            print(f"  Activation memory: {activation_mem:.2f} MB")
            print(f"  Activation per position: {activation_mem * 1024 / seq_len:.2f} KB")
        else:
            print(f"\nSeq len {seq_len}:")
            print(f"  Time: {elapsed*1000:.2f} ms")


if __name__ == "__main__":
    benchmark_memory_and_timing()
