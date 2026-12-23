"""Load a trained model and sample from it.

The checkpoint on disk carries both weights and the model config
the weights were trained with, so inference reconstructs the same
architecture without the caller passing config a second time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from .config import ModelConfig
from .model import MiniCoder
from .tokenizer import CharTokenizer


def load_model(model_dir: Path, device: str = "cpu") -> tuple[MiniCoder, CharTokenizer]:
    tok = CharTokenizer.load(model_dir / "tokenizer.json")
    ckpt = torch.load(model_dir / "model.pt", map_location=device, weights_only=True)
    cfg = ModelConfig(**ckpt["config"])
    model = MiniCoder(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, tok


def sample(
    model_dir: Path,
    prompt: str,
    max_new_tokens: int = 500,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    device: str = "cpu",
) -> str:
    """Generate `max_new_tokens` continuation after `prompt`.

    `temperature` scales the logits before the softmax: higher =
    more random, lower = more deterministic. `top_k` restricts
    sampling to the k most likely next tokens at each step, which
    cuts out the long tail of junk at tiny marginal cost.
    """
    model, tok = load_model(model_dir, device=device)
    ids = tok.encode(prompt)
    if not ids:
        # Seed with a newline so the model has *something* to condition on.
        ids = tok.encode("\n")
    seed = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(seed, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    return tok.decode(out[0].tolist())
