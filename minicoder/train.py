"""Training loop.

Keeps everything one function for readability: we assemble the model
from the tokenizer + model config, run a loop of (sample batch,
forward, backward, step, maybe log), and save a checkpoint whenever
validation loss improves. One file, one function, one loop — no
Lightning, no Accelerate.

AdamW with weight decay is the default optimiser. A linear warmup
over the first few hundred steps keeps the first batches from
blowing up the learned embedding scales.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Tuple

import torch

from .config import ModelConfig, TrainConfig
from .dataset import encode_split, get_batch, load_corpus
from .model import MiniCoder
from .tokenizer import CharTokenizer


def _lr_at(step: int, cfg: TrainConfig) -> float:
    # Linear warmup, then constant. A cosine decay is fancier but
    # adds a hyperparameter; at this scale constant lr is fine.
    if step < cfg.warmup_iters:
        return cfg.learning_rate * (step + 1) / cfg.warmup_iters
    return cfg.learning_rate


@torch.no_grad()
def _estimate_loss(
    model: MiniCoder,
    data: Tuple[torch.Tensor, torch.Tensor],
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> dict:
    """Average loss over `eval_iters` random batches of each split.

    A single-batch estimate at a batch_size of 32 is noisy enough to
    mask real progress, so we average instead.
    """
    out = {}
    was_training = model.training
    model.eval()
    train_data, val_data = data
    for name, d in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            xb, yb = get_batch(d, block_size, batch_size, device)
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
    device: str = "cpu",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    text = load_corpus(corpus_path)
    tok = CharTokenizer.build_from_corpus(text)
    tok.save(out_dir / "tokenizer.json")

    # Bake the tokenizer's vocab size into the model config before we
    # instantiate the model — otherwise the embedding table is the
    # wrong size.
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
    print(f"model parameters: {model.num_parameters():,}")
    print(f"corpus: {len(text):,} chars  vocab: {tok.vocab_size}  "
          f"train: {len(train_data):,}  val: {len(val_data):,}")

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )

    best_val = float("inf")
    start = time.time()
    for step in range(train_cfg.max_iters):
        for pg in optim.param_groups:
            pg["lr"] = _lr_at(step, train_cfg)

        xb, yb = get_batch(train_data, model_cfg.block_size, train_cfg.batch_size, dev)
        _, loss = model(xb, yb)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optim.step()

        if step % train_cfg.log_every == 0 and step > 0:
            elapsed = time.time() - start
            print(f"step {step:>5}  lr {_lr_at(step, train_cfg):.2e}  "
                  f"loss {loss.item():.4f}  ({elapsed:.1f}s)")

        if step % train_cfg.eval_interval == 0 and step > 0:
            metrics = _estimate_loss(
                model, (train_data, val_data),
                model_cfg.block_size, train_cfg.batch_size,
                train_cfg.eval_iters, dev,
            )
            print(f"  eval  train {metrics['train']:.4f}  val {metrics['val']:.4f}")
            if metrics["val"] < best_val:
                best_val = metrics["val"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": model_cfg.__dict__,
                        "step": step,
                        "val_loss": metrics["val"],
                    },
                    out_dir / "model.pt",
                )

    # Always save the final state too, even if it isn't best-val —
    # people will want to inspect what the model looked like at the
    # end of training, not just the best checkpoint.
    torch.save(
        {
            "model": model.state_dict(),
            "config": model_cfg.__dict__,
            "step": train_cfg.max_iters,
        },
        out_dir / "model_final.pt",
    )
    return {"best_val": best_val, "elapsed": time.time() - start}
