"""Model + training config.

Defaults target "runs on a laptop CPU in an hour or two" and
"produces visibly Python-shaped output after a thousand steps."
They are not competitive with any real LM — they're honest for a
learning project.

Tuning knobs, in order of impact:
  - block_size: longer context → the model sees more of the file at
    once, but attention is O(n²) in the sequence length.
  - n_embed / n_head / n_layer: capacity. Doubling any one is
    roughly a 2× slowdown; doubling all three is 8×.
  - batch_size: throughput per step. Smaller = less RAM, more steps.
  - max_iters: training wall-clock time.
"""

from __future__ import annotations

from dataclasses import dataclass


# Hard upper bounds on anything coming out of a checkpoint. A crafted
# .pt could claim block_size=1_000_000 or n_embed=100_000 and OOM the
# process the moment MiniCoder(cfg) allocates the embedding table —
# before load_state_dict ever catches the shape mismatch. These are
# generous for a learning-scale LM but still bound resident memory.
_MAX_BLOCK_SIZE = 8192
_MAX_LAYER = 64
_MAX_HEAD = 64
_MAX_EMBED = 4096
_MAX_VOCAB = 200_000
# Aggregate cap: per-axis limits above can still multiply out to an
# absurd model (e.g. vocab=200k × embed=4k alone is 3.2 GiB of
# embedding weights at fp32). Reject any config whose crude byte
# estimate exceeds this before the allocator touches it.
_MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024


@dataclass
class ModelConfig:
    vocab_size: int = 128     # filled from the tokenizer at build time
    block_size: int = 128     # context window in characters
    n_layer: int = 4
    n_head: int = 4
    n_embed: int = 128
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.n_head <= 0 or self.n_embed <= 0 or self.n_layer <= 0:
            raise ValueError("n_head, n_embed, n_layer must be positive")
        if self.n_embed % self.n_head != 0:
            raise ValueError("n_embed must be divisible by n_head")
        if not (0 < self.block_size <= _MAX_BLOCK_SIZE):
            raise ValueError(f"block_size out of range (1, {_MAX_BLOCK_SIZE}]: {self.block_size}")
        if not (0 < self.n_layer <= _MAX_LAYER):
            raise ValueError(f"n_layer out of range (1, {_MAX_LAYER}]: {self.n_layer}")
        if not (0 < self.n_head <= _MAX_HEAD):
            raise ValueError(f"n_head out of range (1, {_MAX_HEAD}]: {self.n_head}")
        if not (0 < self.n_embed <= _MAX_EMBED):
            raise ValueError(f"n_embed out of range (1, {_MAX_EMBED}]: {self.n_embed}")
        if not (0 < self.vocab_size <= _MAX_VOCAB):
            raise ValueError(f"vocab_size out of range (1, {_MAX_VOCAB}]: {self.vocab_size}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1): {self.dropout}")
        # Aggregate byte estimate. Terms, in order: token+pos
        # embeddings, per-layer attention (qkv + proj ≈ 4 · d²) and
        # MLP (two linears of 4d width ≈ 8 · d²), causal-mask buffers.
        d = self.n_embed
        est = 4 * (
            (self.vocab_size + self.block_size) * d
            + self.n_layer * (12 * d * d + self.block_size * self.block_size)
        )
        if est > _MAX_MODEL_BYTES:
            raise ValueError(
                f"model config would allocate ~{est:,} bytes "
                f"(> {_MAX_MODEL_BYTES:,}); shrink block_size, n_embed, "
                "n_layer or vocab_size"
            )


def model_config_from_mapping(data: dict) -> ModelConfig:
    """Build a ModelConfig from an untrusted mapping (e.g. a checkpoint).

    Allowlists the known fields so an attacker cannot smuggle extra
    kwargs through, then lets __post_init__ bound-check the values.
    """
    allowed = {"vocab_size", "block_size", "n_layer", "n_head", "n_embed", "dropout"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    return ModelConfig(**{k: data[k] for k in allowed if k in data})


@dataclass
class TrainConfig:
    batch_size: int = 32
    learning_rate: float = 3e-4
    # Cosine floor. Keeping it a factor of 10 below the peak means the
    # tail of training still makes progress instead of grinding to a halt.
    min_learning_rate: float = 3e-5
    max_iters: int = 3000
    eval_interval: int = 250
    eval_iters: int = 50       # batches used to estimate loss
    grad_clip: float = 1.0
    weight_decay: float = 0.1
    warmup_iters: int = 100
    # Keep this out of the hot loop; expensive on CPU.
    log_every: int = 50
