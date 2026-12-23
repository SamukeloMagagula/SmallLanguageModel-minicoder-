"""CLI: minicoder build-corpus | train | generate | info."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import ModelConfig, TrainConfig
from .corpus import build_corpus_from_python_stdlib


def _auto_device(preferred: str | None) -> str:
    # Deferred import so `minicoder --help` works even if torch
    # isn't installed yet (useful when someone is reading the CLI
    # before setting up the env).
    if preferred:
        return preferred
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def cmd_build_corpus(args: argparse.Namespace) -> int:
    out = Path(args.out)
    chars = build_corpus_from_python_stdlib(out, max_bytes=args.max_bytes)
    print(f"Wrote {chars:,} chars to {out}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .train import train

    model_cfg = ModelConfig(
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embed=args.n_embed,
        dropout=args.dropout,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_iters=args.max_iters,
    )
    device = _auto_device(args.device)
    print(f"training on {device}")
    info = train(
        corpus_path=Path(args.corpus),
        out_dir=Path(args.out),
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        device=device,
    )
    print(f"done. best val loss = {info['best_val']:.4f}  elapsed {info['elapsed']:.1f}s")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from .generate import sample

    device = _auto_device(args.device)
    out = sample(
        model_dir=Path(args.model),
        prompt=args.prompt,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )
    print(out)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from .generate import load_model

    device = args.device or "cpu"
    model, tok = load_model(Path(args.model), device=device)
    cfg = model.cfg
    print(f"minicoder {__version__}")
    print(f"  vocab size:   {tok.vocab_size}")
    print(f"  block size:   {cfg.block_size}")
    print(f"  layers:       {cfg.n_layer}")
    print(f"  heads:        {cfg.n_head}")
    print(f"  embed dim:    {cfg.n_embed}")
    print(f"  parameters:   {model.num_parameters():,}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="minicoder",
        description="A tiny code-generating language model. No external APIs.",
    )
    p.add_argument("--version", action="version", version=f"minicoder {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    bc = sub.add_parser("build-corpus", help="assemble a training corpus from the Python stdlib")
    bc.add_argument("--out", default="data/corpus.txt", help="output file")
    bc.add_argument("--max-bytes", type=int, default=5_000_000, help="cap total corpus size (bytes)")
    bc.set_defaults(func=cmd_build_corpus)

    tr = sub.add_parser("train", help="train a model from a text corpus")
    tr.add_argument("--corpus", required=True, help="training corpus (one text file)")
    tr.add_argument("--out", default="runs/latest", help="where to save checkpoints")
    tr.add_argument("--block-size", type=int, default=128)
    tr.add_argument("--n-layer", type=int, default=4)
    tr.add_argument("--n-head", type=int, default=4)
    tr.add_argument("--n-embed", type=int, default=128)
    tr.add_argument("--dropout", type=float, default=0.1)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--max-iters", type=int, default=3000)
    tr.add_argument("--device", default=None, help="cpu | cuda (auto if omitted)")
    tr.set_defaults(func=cmd_train)

    gen = sub.add_parser("generate", help="sample text continuing a prompt")
    gen.add_argument("--model", required=True, help="model dir (contains model.pt + tokenizer.json)")
    gen.add_argument("--prompt", default="def ", help="seed text")
    gen.add_argument("--tokens", type=int, default=500, help="chars to generate")
    gen.add_argument("--temperature", type=float, default=0.8)
    gen.add_argument("--top-k", type=int, default=40)
    gen.add_argument("--device", default=None)
    gen.set_defaults(func=cmd_generate)

    info = sub.add_parser("info", help="print the size/shape of a saved model")
    info.add_argument("--model", required=True)
    info.add_argument("--device", default=None)
    info.set_defaults(func=cmd_info)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
