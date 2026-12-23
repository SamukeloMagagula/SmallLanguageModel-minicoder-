"""Load a trained model and sample from it.

The checkpoint on disk carries both weights and the model config
they were trained with, plus a `tokenizer.json` alongside — so
inference reconstructs the same architecture and token mapping
without the caller passing config a second time.

Supports stop strings: pass `--stop "\\n\\n"` on the CLI and the
generation loop halts the first time the decoded output ends with
that string. Multiple stops are OR'd.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import torch

from .config import model_config_from_mapping
from .model import MiniCoder
from .tokenizer import Tokenizer, load_tokenizer


def load_model(model_dir: Path, device: str = "cpu") -> Tuple[MiniCoder, Tokenizer]:
    tok = load_tokenizer(model_dir / "tokenizer.json")
    ckpt = torch.load(model_dir / "model.pt", map_location=device, weights_only=True)
    raw_cfg = ckpt.get("config") or {}
    if not isinstance(raw_cfg, dict):
        raise ValueError("checkpoint config is not a mapping")
    cfg = model_config_from_mapping(raw_cfg)
    model = MiniCoder(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, tok


def _make_stop_check(tokenizer: Tokenizer, stops: List[str]):
    """Return a function suitable for MiniCoder.generate(stop_check=…).

    We decode a short tail of the generated ids each step and look
    for any of the stop strings. Decoding a short tail is cheap and
    tokenizer-agnostic, which matters because char and BPE token
    boundaries don't line up with user-visible string boundaries.
    """
    if not stops:
        return None
    # Pre-encode once isn't enough for BPE — the stop string may not
    # be a sequence of whole tokens. Decode a tail of recent tokens
    # per step. Length cap = longest stop string * 4 (safe upper bound
    # for multi-byte UTF-8 under BPE).
    tail_chars = max((len(s) for s in stops), default=0) * 4

    def check(idx: torch.Tensor) -> bool:
        ids = idx[0, -max(tail_chars, 8):].tolist()
        decoded = tokenizer.decode(ids)
        return any(decoded.endswith(stop) for stop in stops)

    return check


def sample(
    model_dir: Path,
    prompt: str,
    max_new_tokens: int = 500,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    stops: Optional[List[str]] = None,
    device: str = "cpu",
) -> str:
    model, tok = load_model(model_dir, device=device)
    return _sample_with(model, tok, prompt, max_new_tokens, temperature, top_k, stops, device)


def _sample_with(
    model: MiniCoder,
    tok: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    stops: Optional[List[str]],
    device: str,
) -> str:
    """The shared inner loop. `chat` reuses this with a cached model."""
    ids = tok.encode(prompt)
    if not ids:
        ids = tok.encode("\n")
    seed = torch.tensor([ids], dtype=torch.long, device=device)
    check = _make_stop_check(tok, stops or [])
    out = model.generate(
        seed,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        stop_check=check,
    )
    return tok.decode(out[0].tolist())
