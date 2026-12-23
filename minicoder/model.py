"""Decoder-only transformer.

Structurally identical to nanoGPT (Karpathy) and to the decoder half
of every modern LLM:

  tokens → embedding + positional embedding → N × [
     layer_norm → multi-head causal self-attention → residual
     layer_norm → MLP (GELU) → residual
  ] → layer_norm → linear → next-token logits

The only thing worth reading carefully is `CausalSelfAttention`. The
causal mask is a lower-triangular matrix that zeroes out "future"
positions before softmax, so position t can only attend to 0..t.
That's what makes this a language model instead of a bag-of-words
classifier.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_embed = cfg.n_embed
        self.head_dim = cfg.n_embed // cfg.n_head

        # One linear projection produces Q, K, V stacked; cheaper than
        # three separate layers and the standard way to do it.
        self.qkv = nn.Linear(cfg.n_embed, 3 * cfg.n_embed, bias=False)
        self.proj = nn.Linear(cfg.n_embed, cfg.n_embed, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Lower-triangular mask: position i cannot look at j > i.
        # Registered as a buffer so it moves with .to(device) but
        # isn't a trained parameter.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embed, dim=2)
        # (B, T, n_head, head_dim) → (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Attention scores. Scale by 1/sqrt(head_dim) to keep the
        # softmax's input variance under control at larger head_dim.
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        # Stash a copy of the attention weights before dropout for
        # inspection — the dropout step mutates them, so take the
        # snapshot of the "clean" weights.
        weights = att.detach() if return_attn else None
        att = self.attn_drop(att)

        y = att @ v                                          # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)     # merge heads back
        out = self.resid_drop(self.proj(y))
        if return_attn:
            return out, weights  # type: ignore[return-value]
        return out


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        # 4× expansion is the long-standing convention — enough extra
        # capacity for the per-token nonlinearity without blowing the
        # parameter count.
        self.fc = nn.Linear(cfg.n_embed, 4 * cfg.n_embed)
        self.proj = nn.Linear(4 * cfg.n_embed, cfg.n_embed)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """One transformer layer: pre-norm attention + residual, pre-norm MLP + residual."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embed)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embed)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        if return_attn:
            delta, weights = self.attn(self.ln1(x), return_attn=True)
            x = x + delta
            x = x + self.mlp(self.ln2(x))
            return x, weights
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniCoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embed)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embed)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embed)
        self.head = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)
        # Tying the output projection to the token embedding is a
        # standard trick: fewer parameters, no observed harm.
        self.head.weight = self.tok_emb.weight

        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        # Count once so the CLI can print it without a second traversal.
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> "list[tuple[str, int]]":
        """Per-component parameter counts for `info`.

        Groups token+pos embeddings together (they're tied in weight
        but counted once), each transformer block together, and the
        final layer norm + head together. Lets you see where the
        model's capacity actually lives — usually the attention
        blocks, which is the whole point of this architecture.
        """
        groups = [
            ("embeddings (token + pos)", self.tok_emb.weight.numel() + self.pos_emb.weight.numel()),
        ]
        for i, block in enumerate(self.blocks):
            groups.append((f"block {i}", sum(p.numel() for p in block.parameters())))
        # ln_f + head (head.weight is tied to tok_emb; count only the
        # unique parameters of ln_f here so the total adds up right).
        groups.append(("final ln", sum(p.numel() for p in self.ln_f.parameters())))
        return groups

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(
                f"sequence length {T} exceeds block_size {self.cfg.block_size}"
            )
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def attention_maps(self, idx: torch.Tensor) -> "list[torch.Tensor]":
        """Run a forward pass and return one attention tensor per block.

        Shape per tensor: (B, n_head, T, T). The user picks a layer /
        head / position to visualise in the CLI.
        """
        self.eval()
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        maps: list[torch.Tensor] = []
        for block in self.blocks:
            x, w = block(x, return_attn=True)
            maps.append(w)
        return maps

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        stop_check=None,
    ) -> torch.Tensor:
        """Sample tokens autoregressively from a seed sequence.

        The seed can be shorter than block_size; the generation loop
        crops the context to the trailing block_size tokens at each
        step so the model always sees a legal input length.

        `stop_check` is an optional callable taking the current batch
        of token ids (shape (B, T)) and returning True when sampling
        should stop. The caller wires this to look for a stop string
        decoded from the tail; the model itself stays tokenizer-
        agnostic.
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.cfg.block_size else idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                # Mask everything below the top-k'th logit before softmax.
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
            if stop_check is not None and stop_check(idx):
                break
        return idx
