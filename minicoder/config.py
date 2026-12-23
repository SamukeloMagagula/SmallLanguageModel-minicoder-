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


@dataclass
class ModelConfig:
    vocab_size: int = 128     # filled from the tokenizer at build time
    block_size: int = 128     # context window in characters
    n_layer: int = 4
    n_head: int = 4
    n_embed: int = 128
    dropout: float = 0.1

    def __post_init__(self) -> None:
        assert self.n_embed % self.n_head == 0, "n_embed must be divisible by n_head"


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
