"""Corpus loading and synthetic MQAR batches."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_enwik8(train_bytes: int = 90_000_000, val_bytes: int = 5_000_000):
    path = DATA / "enwik8"
    if not path.exists():
        return None
    raw = path.read_bytes()
    train = torch.tensor(list(raw[:train_bytes]), dtype=torch.long)
    val = torch.tensor(list(raw[train_bytes : train_bytes + val_bytes]), dtype=torch.long)
    return train, val, 256, "enwik8"


def load_shakespeare():
    for p in (DATA / "tinyshakespeare.txt", ROOT / "src" / "tinyshakespeare.txt"):
        if p.exists():
            text = p.read_text(encoding="utf-8")
            break
    else:
        return None
    train_chars, val_chars = 900_000, 111_539
    if len(text) < train_chars + 10_000:
        # tiny file: 90/10 split
        cut = int(len(text) * 0.9)
        train_s, val_s = text[:cut], text[cut:]
    else:
        train_s, val_s = text[:train_chars], text[train_chars : train_chars + val_chars]
    chars = sorted(set(train_s + val_s))
    c2i = {c: i for i, c in enumerate(chars)}
    def enc(s):
        return torch.tensor([c2i[c] for c in s], dtype=torch.long)
    return enc(train_s), enc(val_s), len(chars), "shakespeare"


def load_corpus():
    data = load_enwik8()
    if data is not None:
        return data
    data = load_shakespeare()
    if data is not None:
        return data
    raise FileNotFoundError("no enwik8 or tinyshakespeare in ~/wfr-scale/data")


def random_windows(data: torch.Tensor, seq_len: int, batch: int, device):
    hi = data.size(0) - seq_len
    starts = torch.randint(0, hi, (batch,))
    rows = torch.stack([data[int(s) : int(s) + seq_len] for s in starts.tolist()], 0)
    return rows.to(device)


def next_token_ce(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        tokens[:, 1:].reshape(-1),
    )


def make_mqar_batch(batch: int, seq_len: int, n_pairs: int, n_keys: int, n_values: int, device):
    assert 3 * n_pairs <= seq_len
    keys = torch.randint(2, 2 + n_keys, (batch, n_pairs), device=device)
    vals = torch.randint(2 + n_keys, 2 + n_keys + n_values, (batch, n_pairs), device=device)
    for b in range(batch):
        seen = set()
        for i in range(n_pairs):
            k = int(keys[b, i])
            tries = 0
            while k in seen and tries < 30:
                k = int(torch.randint(2, 2 + n_keys, (1,), device=device))
                tries += 1
            keys[b, i] = k
            seen.add(k)
    kv = torch.stack([keys, vals], dim=-1).reshape(batch, 2 * n_pairs)
    perm = torch.stack([torch.randperm(n_pairs, device=device) for _ in range(batch)])
    queries = keys.gather(1, perm)
    q_vals = vals.gather(1, perm)
    pad_len = seq_len - (3 * n_pairs)
    pad = torch.zeros(batch, pad_len, dtype=torch.long, device=device)
    inp = torch.cat([kv, pad, queries], dim=1)
    tgt = torch.zeros(batch, seq_len, dtype=torch.long, device=device)
    tgt[:, -n_pairs:] = q_vals
    mask = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    mask[:, -n_pairs:] = True
    return inp, tgt, mask


def masked_ce(logits, tgt, mask):
    v = logits.size(-1)
    ce = F.cross_entropy(logits.reshape(-1, v), tgt.reshape(-1), reduction="none").view_as(tgt)
    return (ce * mask).sum() / mask.sum().clamp(min=1)


def masked_acc(logits, tgt, mask) -> float:
    pred = logits.argmax(dim=-1)
    return float(((pred == tgt) & mask).sum().item() / max(1, int(mask.sum().item())))
