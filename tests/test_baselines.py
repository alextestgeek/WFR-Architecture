# SPDX-License-Identifier: Apache-2.0
"""
N-gram baselines: unigram, bigram, and trigram cross-entropy on WikiText-2.
"""

import sys
from pathlib import Path
from collections import defaultdict, Counter
import math
import torch

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


def load_wikitext2_chars():
    """Load WikiText-2 as character sequences."""
    # Try to load from HF cache
    try:
        from datasets import load_from_disk
        ds_path = repo_root / "data" / "hf" / "wikitext-2-raw-v1"
        if ds_path.exists():
            dataset = load_from_disk(str(ds_path))
            train_text = " ".join(dataset["train"]["text"])
            val_text = " ".join(dataset["validation"]["text"])
            test_text = " ".join(dataset["test"]["text"])
            return train_text, val_text, test_text
    except:
        pass
    
    print("WikiText-2 not found. Please run: python data/hf/download_wikitext2.py")
    return None, None, None


def compute_unigram_ce(train_text, eval_text):
    """Compute unigram cross-entropy."""
    # Count character frequencies in training
    counts = Counter(train_text)
    total = sum(counts.values())
    
    # Compute log probability for each char in eval
    log_probs = []
    for char in eval_text:
        count = counts.get(char, 0)
        # Laplace smoothing
        prob = (count + 1) / (total + len(counts) + 1)
        log_probs.append(math.log(prob))
    
    # Cross-entropy is negative mean log probability
    ce = -sum(log_probs) / len(log_probs)
    return ce


def compute_bigram_ce(train_text, eval_text):
    """Compute bigram cross-entropy."""
    # Count bigrams in training
    bigram_counts = defaultdict(Counter)
    for i in range(len(train_text) - 1):
        bigram_counts[train_text[i]][train_text[i+1]] += 1
    
    # Count unigrams for smoothing
    unigram_counts = Counter(train_text)
    vocab_size = len(unigram_counts)
    
    # Compute log probability for each char in eval
    log_probs = []
    for i in range(len(eval_text) - 1):
        context = eval_text[i]
        next_char = eval_text[i+1]
        
        context_count = unigram_counts.get(context, 0)
        bigram_count = bigram_counts[context].get(next_char, 0)
        
        # Laplace smoothing
        prob = (bigram_count + 1) / (context_count + vocab_size + 1)
        log_probs.append(math.log(prob))
    
    ce = -sum(log_probs) / len(log_probs)
    return ce


def compute_trigram_ce(train_text, eval_text):
    """Compute trigram cross-entropy."""
    # Count trigrams and bigrams in training
    trigram_counts = defaultdict(lambda: defaultdict(Counter))
    bigram_counts = defaultdict(Counter)
    
    for i in range(len(train_text) - 2):
        c1, c2, c3 = train_text[i], train_text[i+1], train_text[i+2]
        trigram_counts[c1][c2][c3] += 1
        bigram_counts[c1][c2] += 1
    
    unigram_counts = Counter(train_text)
    vocab_size = len(unigram_counts)
    
    # Compute log probability for each char in eval
    log_probs = []
    for i in range(len(eval_text) - 2):
        c1, c2, c3 = eval_text[i], eval_text[i+1], eval_text[i+2]
        
        bigram_count = bigram_counts[c1].get(c2, 0)
        trigram_count = trigram_counts[c1][c2].get(c3, 0)
        
        # Laplace smoothing
        prob = (trigram_count + 1) / (bigram_count + vocab_size + 1)
        log_probs.append(math.log(prob))
    
    ce = -sum(log_probs) / len(log_probs)
    return ce


def main():
    print("Loading WikiText-2...")
    train_text, val_text, test_text = load_wikitext2_chars()
    
    if train_text is None:
        return
    
    print(f"Train: {len(train_text):,} chars")
    print(f"Val: {len(val_text):,} chars")
    print(f"Test: {len(test_text):,} chars")
    print()
    
    print("Computing baselines on validation set...")
    unigram_ce = compute_unigram_ce(train_text, val_text)
    bigram_ce = compute_bigram_ce(train_text, val_text)
    trigram_ce = compute_trigram_ce(train_text, val_text)
    
    print(f"Unigram CE:  {unigram_ce:.4f}")
    print(f"Bigram CE:   {bigram_ce:.4f}")
    print(f"Trigram CE:  {trigram_ce:.4f}")


if __name__ == "__main__":
    main()
