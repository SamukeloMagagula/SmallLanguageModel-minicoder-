"""Training loop.

Assembles the model from a corpus + tokenizer, trains it, saves
best-val and final checkpoints. One file, one function, one loop.

Features beyond the obvious SGD step:

  - **Cosine LR schedule with warmup.** Linear ramp up for the first
    few hundred steps, then cosine decay down to `min_lr`. Keeps
    early batches stable and tails off learning rate as the model
    settles.
  - **Mixed precision (torch.amp).** On CUDA this halves memory and
    roughly doubles throughput; on CPU `autocast` is a no-op so the
    same code path works on both.
  - **Resume.** `--resume path` reloads the model, optimizer, step,
    and best-val-so-far so an interrupted run continues cleanly.
  - **Weight-decay split.** Decay only the 2D parameters (linear
    weights, embeddings). Decaying biases and layer-norm scales
    hurts more than it helps.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn

from .config import ModelConfig, TrainConfig
from .dataset import encode_split, get_batch, load_corpus
from .model import MiniCoder
from .tokenizer import BPETokenizer, CharTokenizer, Tokenizer, load_tokenizer


def _cosine_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup then cosine decay to `min_lr`."""
    if step < cfg.warmup_iters:
        return cfg.learning_rate * (step + 1) / cfg.warmup_iters
    # After warmup, interpolate from `learning_rate` down to `min_lr`.
    progress = (step - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    progress = min(max(progress, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_learning_rate + (cfg.learning_rate - cfg.min_learning_rate) * cos


def _build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """AdamW with weight decay applied only to 2D tensors.

    The convention (from GPT / Chinchilla papers): decay matmul
    weights and embeddings; don't decay biases or layer-norm scales.
    The split keeps training stable at higher weight-decay values.
    """
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(0.9, 0.95))


@torch.no_grad()
def _estimate_loss(
    model: MiniCoder,
    data: Tuple[torch.Tensor, torch.Tensor],
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
    use_amp: bool,
) -> dict:
    out = {}
    was_training = model.training
    model.eval()
    train_data, val_data = data
    for name, d in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            xb, yb = get_batch(d, block_size, batch_size, device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                _, loss = model(xb, yb)
            losses[i] = loss.item()
        out[name] = float(losses.mean())
    if was_training:
        model.train()
    return out


def train(
    corpus_path: Path,
    out_dir: Path,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    tokenizer_kind: str = "char",
    bpe_vocab_size: int = 2048,
    resume_from: Optional[Path] = None,
    device: str = "cpu",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    # 1. Tokenizer: build fresh from the corpus, or reuse the one
    #    baked into a resume checkpoint. Reuse is essential — a
    #    different tokenizer gives a different vocab size, which
    #    means the embedding table has the wrong dimensions.
    tok: Tokenizer
    if resume_from is not None:
        tok = load_tokenizer(resume_from.parent / "tokenizer.json")
    else:
        text_preview = load_corpus(corpus_path)
        if tokenizer_kind == "bpe":
            print(f"training BPE tokenizer (target vocab={bpe_vocab_size})...")
            tok = BPETokenizer.train(text_preview, vocab_size=bpe_vocab_size, verbose=True)
        else:
            tok = CharTokenizer.build_from_corpus(text_preview)
        tok.save(out_dir / "tokenizer.json")

    # 2. Encode the corpus once with the tokenizer we just locked in.
    text = load_corpus(corpus_path)
    model_cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        block_size=model_cfg.block_size,
        n_layer=model_cfg.n_layer,
        n_head=model_cfg.n_head,
        n_embed=model_cfg.n_embed,
        dropout=model_cfg.dropout,
    )
    train_data, val_data = encode_split(text, tok)
    model = MiniCoder(model_cfg).to(dev)
    optim = _build_optimizer(model, train_cfg)

    use_amp = dev.type == "cuda"  # amp.GradScaler only helps on CUDA
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val = float("inf")
    start_step = 0

    # 3. Resume state if asked. Carries model weights, optimizer,
    #    step counter, best-val-so-far. The LR schedule is rebuilt
    #    from the step number, so no need to serialise it.
    if resume_from is not None:
        # weights_only=True refuses to unpickle arbitrary Python
        # classes; the checkpoints we write contain only tensors +
        # plain dicts of ints/floats, so this is enough and avoids
        # the arbitrary-code-execution risk of the default loader.
        ckpt = torch.load(resume_from, map_location=dev, weights_only=True)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optim.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("val_loss", best_val))
        print(f"resumed from step {start_step}  best val {best_val:.4f}")

    print(f"model parameters: {model.num_parameters():,}")
    print(f"corpus: {len(text):,} chars  vocab: {tok.vocab_size}  "
          f"train tokens: {len(train_data):,}  val tokens: {len(val_data):,}")

    history: list[dict] = []
    start_time = time.time()
    for step in range(start_step, train_cfg.max_iters):
        for pg in optim.param_groups:
            pg["lr"] = _cosine_lr(step, train_cfg)

        xb, yb = get_batch(train_data, model_cfg.block_size, train_cfg.batch_size, dev)
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            _, loss = model(xb, yb)

        optim.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        scaler.step(optim)
        scaler.update()

        if step % train_cfg.log_every == 0 and step > start_step:
            elapsed = time.time() - start_time
            print(f"step {step:>5}  lr {_cosine_lr(step, train_cfg):.2e}  "
                  f"loss {loss.item():.4f}  ({elapsed:.1f}s)")

        if step % train_cfg.eval_interval == 0 and step > start_step:
            metrics = _estimate_loss(
                model, (train_data, val_data),
                model_cfg.block_size, train_cfg.batch_size,
                train_cfg.eval_iters, dev, use_amp,
            )
            history.append({"step": step, **metrics})
            print(f"  eval  train {metrics['train']:.4f}  val {metrics['val']:.4f}")
            if metrics["val"] < best_val:
                best_val = metrics["val"]
                _save(out_dir / "model.pt", model, optim, model_cfg, step, best_val)

    _save(out_dir / "model_final.pt", model, optim, model_cfg, train_cfg.max_iters, best_val)
    return {"best_val": best_val, "elapsed": time.time() - start_time, "history": history}


def _save(
    path: Path,
    model: MiniCoder,
    optim: torch.optim.Optimizer,
    cfg: ModelConfig,
    step: int,
    val_loss: float,
) -> None:
    """Save a self-contained checkpoint.

    The config dict goes in alongside the weights so inference and
    resume rebuild the same architecture without the caller having
    to supply it.
    """
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optim.state_dict(),
            "config": cfg.__dict__,
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )
