"""CLI: minicoder build-corpus | train | generate | chat | attention | info."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import ModelConfig, TrainConfig
from .corpus import build_corpus_from_dir, build_corpus_from_python_stdlib


def _auto_device(preferred: str | None) -> str:
    if preferred:
        return preferred
    # Deferred import so `minicoder --help` works even without torch.
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------- subcommands --------------------------------------------------


def cmd_build_corpus(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if args.src:
        src = Path(args.src)
        exts = [e.strip() for e in args.ext.split(",") if e.strip()]
        n = build_corpus_from_dir(src, out, extensions=exts, max_bytes=args.max_bytes)
    else:
        n = build_corpus_from_python_stdlib(out, max_bytes=args.max_bytes)
    print(f"Wrote {n:,} chars to {out}")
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
        min_learning_rate=args.min_lr,
        max_iters=args.max_iters,
    )
    device = _auto_device(args.device)
    print(f"training on {device}  tokenizer={args.tokenizer}")
    resume = Path(args.resume) if args.resume else None
    info = train(
        corpus_path=Path(args.corpus),
        out_dir=Path(args.out),
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        tokenizer_kind=args.tokenizer,
        bpe_vocab_size=args.bpe_vocab,
        resume_from=resume,
        device=device,
    )
    print(f"done. best val loss = {info['best_val']:.4f}  elapsed {info['elapsed']:.1f}s")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from .generate import sample

    device = _auto_device(args.device)
    stops = args.stop or []
    # argparse hands back raw strings; unescape \n / \t so a shell-
    # passed "\\n\\n" becomes the two-newline string the user meant.
    stops = [_unescape(s) for s in stops]
    out = sample(
        model_dir=Path(args.model),
        prompt=_unescape(args.prompt),
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        stops=stops,
        device=device,
    )
    print(out)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    """Interactive REPL: load the model once, prompt in a loop.

    Each turn runs one `sample` call on the user's line. History is
    *not* passed back into the prompt — the model has no concept of a
    conversation, this is just an autocomplete loop that doesn't pay
    the model-load tax on every call.
    """
    from .generate import _sample_with, load_model

    device = _auto_device(args.device)
    print(f"loading model from {args.model}...")
    model, tok = load_model(Path(args.model), device=device)
    print(f"model loaded ({model.num_parameters():,} parameters). "
          "Type a prompt, or Ctrl-D / /quit to exit. "
          f"Each turn generates up to {args.tokens} tokens.")
    stops = [_unescape(s) for s in (args.stop or [])] or None
    while True:
        try:
            line = input("prompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.strip() in ("/quit", "/exit"):
            break
        if not line:
            continue
        out = _sample_with(
            model, tok, _unescape(line),
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            stops=stops,
            device=device,
        )
        print(out)
        print()
    return 0


def cmd_shell(args: argparse.Namespace) -> int:
    from .shell import run_shell

    device = _auto_device(args.device)
    return run_shell(Path(args.model), device=device)


def cmd_attention(args: argparse.Namespace) -> int:
    """Dump per-layer attention weights for a prompt.

    Saves the raw weights as a .npz (one array per layer, shape
    (n_head, T, T)). If matplotlib is importable, also saves a PNG
    grid showing each head's attention for the chosen layer.
    """
    import numpy as np
    import torch

    from .generate import load_model

    device = _auto_device(args.device)
    model, tok = load_model(Path(args.model), device=device)
    ids = tok.encode(_unescape(args.prompt))
    if not ids:
        raise SystemExit("error: empty prompt")
    idx = torch.tensor([ids[-model.cfg.block_size:]], dtype=torch.long, device=device)
    maps = model.attention_maps(idx)   # list of (B, H, T, T)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"layer{i}": m[0].cpu().numpy() for i, m in enumerate(maps)}
    np.savez(out, **arrays)
    print(f"saved attention weights to {out}")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("(matplotlib not installed; skipping plot. pip install matplotlib)")
            return 0
        layer = args.layer if args.layer is not None else len(maps) - 1
        weights = maps[layer][0].cpu().numpy()   # (H, T, T)
        n_head = weights.shape[0]
        cols = min(4, n_head)
        rows = (n_head + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
        axes = axes.flatten() if n_head > 1 else [axes]
        for h in range(n_head):
            ax = axes[h]
            ax.imshow(weights[h], aspect="auto", cmap="viridis")
            ax.set_title(f"layer {layer} / head {h}")
            ax.set_xticks([])
            ax.set_yticks([])
        for h in range(n_head, len(axes)):
            axes[h].axis("off")
        png = out.with_suffix(".png")
        fig.tight_layout()
        fig.savefig(png, dpi=120)
        print(f"saved attention plot to {png}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from .generate import load_model

    device = _auto_device(args.device)
    model, tok = load_model(Path(args.model), device=device)
    cfg = model.cfg
    print(f"minicoder {__version__}")
    print(f"  tokenizer:    {type(tok).__name__}  vocab={tok.vocab_size}")
    print(f"  block size:   {cfg.block_size}")
    print(f"  layers:       {cfg.n_layer}")
    print(f"  heads:        {cfg.n_head}")
    print(f"  embed dim:    {cfg.n_embed}")
    total = model.num_parameters()
    print(f"  parameters:   {total:,}")
    print()
    print("  breakdown:")
    for name, count in model.parameter_breakdown():
        pct = 100 * count / total if total else 0
        print(f"    {name:<28} {count:>12,}  ({pct:5.1f}%)")
    return 0


# ---------- helpers ------------------------------------------------------


def _unescape(s: str) -> str:
    """Interpret common backslash escapes in CLI args: \\n, \\t, \\r.

    argparse hands user input through literally, so a user typing
    --stop "\\n\\n" wants two newlines, not four characters.
    """
    return (
        s.replace("\\n", "\n")
         .replace("\\t", "\t")
         .replace("\\r", "\r")
    )


# ---------- parser -------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="minicoder",
        description="A tiny code-generating language model. No external APIs.",
    )
    p.add_argument("--version", action="version", version=f"minicoder {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    bc = sub.add_parser("build-corpus", help="assemble a training corpus")
    bc.add_argument("--src", help="source directory (if omitted, uses Python stdlib)")
    bc.add_argument("--ext", default="py", help="comma-separated file extensions (default: py)")
    bc.add_argument("--out", default="data/corpus.txt", help="output file")
    bc.add_argument("--max-bytes", type=int, default=5_000_000, help="cap total corpus size (bytes)")
    bc.set_defaults(func=cmd_build_corpus)

    tr = sub.add_parser("train", help="train a model from a text corpus")
    tr.add_argument("--corpus", required=True, help="training corpus (one text file)")
    tr.add_argument("--out", default="runs/latest", help="where to save checkpoints")
    tr.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    tr.add_argument("--bpe-vocab", type=int, default=2048, help="BPE vocab target (if --tokenizer bpe)")
    tr.add_argument("--block-size", type=int, default=128)
    tr.add_argument("--n-layer", type=int, default=4)
    tr.add_argument("--n-head", type=int, default=4)
    tr.add_argument("--n-embed", type=int, default=128)
    tr.add_argument("--dropout", type=float, default=0.1)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--min-lr", type=float, default=3e-5, help="floor for the cosine LR schedule")
    tr.add_argument("--max-iters", type=int, default=3000)
    tr.add_argument("--resume", help="path to a checkpoint (.pt) to resume from")
    tr.add_argument("--device", default=None, help="cpu | cuda (auto if omitted)")
    tr.set_defaults(func=cmd_train)

    gen = sub.add_parser("generate", help="sample text continuing a prompt")
    gen.add_argument("--model", required=True, help="model dir (contains model.pt + tokenizer.json)")
    gen.add_argument("--prompt", default="def ", help="seed text (supports \\n, \\t)")
    gen.add_argument("--tokens", type=int, default=500)
    gen.add_argument("--temperature", type=float, default=0.8)
    gen.add_argument("--top-k", type=int, default=40)
    gen.add_argument("--stop", action="append", default=None, help="stop string (repeatable; supports \\n)")
    gen.add_argument("--device", default=None)
    gen.set_defaults(func=cmd_generate)

    ch = sub.add_parser("chat", help="interactive REPL — load once, prompt many times")
    ch.add_argument("--model", required=True)
    ch.add_argument("--tokens", type=int, default=300)
    ch.add_argument("--temperature", type=float, default=0.8)
    ch.add_argument("--top-k", type=int, default=40)
    ch.add_argument("--stop", action="append", default=None, help="stop string (repeatable)")
    ch.add_argument("--device", default=None)
    ch.set_defaults(func=cmd_chat)

    sh = sub.add_parser("shell", help="interactive coding REPL — slash commands, file seeding, syntax highlight")
    sh.add_argument("--model", required=True)
    sh.add_argument("--device", default=None)
    sh.set_defaults(func=cmd_shell)

    att = sub.add_parser("attention", help="dump attention weights for a prompt")
    att.add_argument("--model", required=True)
    att.add_argument("--prompt", required=True)
    att.add_argument("--out", default="attention.npz", help="output .npz path")
    att.add_argument("--plot", action="store_true", help="also save a PNG (requires matplotlib)")
    att.add_argument("--layer", type=int, default=None, help="layer to plot (default: last)")
    att.add_argument("--device", default=None)
    att.set_defaults(func=cmd_attention)

    info = sub.add_parser("info", help="print the size/shape and parameter breakdown of a saved model")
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
