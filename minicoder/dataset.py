"""Corpus loader and batcher.

The training corpus is one text file. We encode it once into a
single long tensor of token ids, split 90/10 into train/val, and
yield random windows of `block_size` characters at each training
step. Input is `block_size` characters; target is the same window
shifted by one — classic next-char prediction.

Holding the whole corpus in memory is fine at this scale (a few MB
of Python source compiles to a tensor of the same order). For larger
corpora you'd memory-map it instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch

from .tokenizer import CharTokenizer


def load_corpus(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text:
        raise ValueError(f"corpus {path} is empty")
    return text


def encode_split(
    text: str, tokenizer: CharTokenizer, train_frac: float = 0.9
) -> Tuple[torch.Tensor, torch.Tensor]:
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(train_frac * len(ids))
    return ids[:split], ids[split:]


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` windows of length `block_size`.

    Each window produces (x, y) where y is x shifted by one position —
    the model predicts the next character at every position in the
    window, which is 128× more training signal per window than
    predicting only at the end would give.
    """
    if len(data) <= block_size:
        raise ValueError(
            f"corpus is shorter ({len(data)} tokens) than block_size ({block_size})"
        )
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + 1 + block_size] for s in starts])
    return x.to(device), y.to(device)
