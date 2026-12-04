# SPDX-License-Identifier: Apache-2.0
"""
Test causality: perturbing future tokens must not change earlier logits.
Test batch independence: other batch items must not leak into predictions.
"""

import torch
from wfr_lm import WFRLM
from wfr.core import WFRNetwork


def test_causality_no_future_leakage():
    """Changing token at position t+k (k>0) must not change logits at position t."""
    torch.manual_seed(42)
    
    core = WFRNetwork(
        num_phases=16,
        num_fractal_levels=6,
        num_resonance_layers=4,
        homeostatic_enabled=False,
    )
    model = WFRLM(
        core_network=core,
        vocab_size=100,
        num_phases=16,
        readout_feat_dim=8,
    )
    model.eval()
    
    seq_len = 32
    batch_size = 2
    
    # Create two sequences that differ only at position 20
    tokens1 = torch.randint(0, 100, (batch_size, seq_len))
    tokens2 = tokens1.clone()
    tokens2[:, 20] = (tokens1[:, 20] + 1) % 100  # Perturb position 20
    
    positions = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    
    with torch.no_grad():
        out1 = model(positions, tokens1)
        out2 = model(positions, tokens2)
    
    # Logits at positions 0-19 must be identical
    for t in range(20):
        logits_diff = (out1.logits[:, t, :] - out2.logits[:, t, :]).abs().max()
        assert logits_diff < 1e-5, f"Position {t} changed when position 20 was perturbed (diff={logits_diff})"
    
    # Logits at position 20 and after may differ (this is expected)


def test_batch_independence():
    """Predictions for one batch item must not depend on other items in the batch."""
    torch.manual_seed(43)
    
    core = WFRNetwork(
        num_phases=16,
        num_fractal_levels=6,
        num_resonance_layers=4,
        homeostatic_enabled=False,
    )
    model = WFRLM(
        core_network=core,
        vocab_size=100,
        num_phases=16,
        readout_feat_dim=8,
    )
    model.eval()
    
    seq_len = 32
    
    # Create a batch with two different sequences
    tokens_batch = torch.randint(0, 100, (2, seq_len))
    positions_batch = torch.arange(seq_len).unsqueeze(0).expand(2, -1)
    
    # Process as batch
    with torch.no_grad():
        out_batch = model(positions_batch, tokens_batch)
    
    # Process individually
    with torch.no_grad():
        out_0 = model(positions_batch[0:1], tokens_batch[0:1])
        out_1 = model(positions_batch[1:2], tokens_batch[1:2])
    
    # Results must match
    logits_diff_0 = (out_batch.logits[0] - out_0.logits[0]).abs().max()
    logits_diff_1 = (out_batch.logits[1] - out_1.logits[0]).abs().max()
    
    assert logits_diff_0 < 1e-5, f"Batch item 0 differs from individual (diff={logits_diff_0})"
    assert logits_diff_1 < 1e-5, f"Batch item 1 differs from individual (diff={logits_diff_1})"


if __name__ == "__main__":
    test_causality_no_future_leakage()
    test_batch_independence()
    print("All causality tests passed!")
