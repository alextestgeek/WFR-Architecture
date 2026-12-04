# SPDX-License-Identifier: Apache-2.0
"""
Multi-Query Associative Recall (MQAR) test.

Tests whether the model can recall values associated with keys seen earlier
in the sequence.
"""

import sys
from pathlib import Path
import torch
import torch.nn.functional as F

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from wfr_lm import WFRLM
from wfr.core import WFRNetwork


def generate_mqar_sequence(num_pairs=5, vocab_size=20, seq_separator=10):
    """
    Generate MQAR sequence: k1 v1 k2 v2 ... kN vN | k1 ? k3 ? ...
    
    Format: pairs of (key, value), then separator, then queries.
    Model should predict the value when it sees a key after the separator.
    """
    keys = torch.randint(0, vocab_size // 2, (num_pairs,))
    values = torch.randint(vocab_size // 2, vocab_size, (num_pairs,))
    
    # Ensure unique keys
    keys = torch.unique(keys)
    if len(keys) < num_pairs:
        # Regenerate if not enough unique keys
        return generate_mqar_sequence(num_pairs, vocab_size, seq_separator)
    
    keys = keys[:num_pairs]
    values = values[:num_pairs]
    
    # Build sequence: k1 v1 k2 v2 ... sep k1 ? k2 ? ...
    sequence = []
    targets = []
    
    # Store phase
    for k, v in zip(keys, values):
        sequence.append(k.item())
        sequence.append(v.item())
    
    # Separator
    sequence.append(seq_separator)
    
    # Recall phase: query each key
    for k, v in zip(keys, values):
        sequence.append(k.item())
        # Target is the value
        targets.append((len(sequence) - 1, v.item()))
    
    return torch.tensor(sequence), targets


def test_mqar(num_examples=10, num_pairs=3, vocab_size=20):
    """Test MQAR capability."""
    torch.manual_seed(47)
    
    core = WFRNetwork(
        num_phases=16,
        num_fractal_levels=6,
        num_resonance_layers=4,
        homeostatic_enabled=False,
    )
    
    model = WFRLM(
        core_network=core,
        vocab_size=vocab_size,
        num_phases=16,
        readout_feat_dim=8,
    )
    
    model.eval()
    
    correct = 0
    total = 0
    
    print(f"Testing MQAR with {num_pairs} key-value pairs, {num_examples} examples...")
    print("(Note: untrained model, random performance expected)\n")
    
    for ex_idx in range(num_examples):
        sequence, targets = generate_mqar_sequence(num_pairs, vocab_size)
        
        # Expand to batch
        tokens = sequence.unsqueeze(0)
        positions = torch.arange(len(sequence)).unsqueeze(0)
        
        with torch.no_grad():
            out = model(positions, tokens)
        
        # Check predictions at target positions
        for pos, target_value in targets:
            logits = out.logits[0, pos, :]
            predicted = logits.argmax().item()
            
            if predicted == target_value:
                correct += 1
            total += 1
    
    accuracy = correct / total if total > 0 else 0
    random_baseline = 1.0 / vocab_size
    
    print(f"MQAR Accuracy: {accuracy:.2%} ({correct}/{total})")
    print(f"Random baseline: {random_baseline:.2%}")
    print(f"Status: {'PASS' if accuracy > random_baseline else 'Expected (untrained)'}")


if __name__ == "__main__":
    test_mqar()
