"""Corpus assembly.

Two entry points:

  - `build_corpus_from_dir(src, out)` — walk any directory, concat
    matching files with a sentinel between them. Use this to train
    on your own code, a specific library, or anything else on disk.
  - `build_corpus_from_python_stdlib(out)` — a thin wrapper over the
    directory walker pointed at this machine's Python stdlib. Kept
    for convenience because it was the original demo corpus.

Files are separated with `# ===== file: <path> =====` so the model
can (in principle) learn where one file ends and the next begins.
That marker is also what the generate step's "stop at file boundary"
criterion keys on.
"""

from __future__ import annotations

import sys
import sysconfig
from pathlib import Path
from typing import Iterable, Sequence


_FILE_MARKER = "\n\n# ===== file: {name} =====\n\n"
# Per-file cap. `max_bytes` caps the output corpus, but without a
# per-file limit a single 10 GB .py under --src would be loaded whole
# before the total check fires. 8 MiB is comfortably bigger than any
# real source file.
_MAX_FILE_BYTES = 8 * 1024 * 1024
# Directory names skipped by default — bulky and noisier than
# the core material for most purposes.
_DEFAULT_EXCLUDES = {
    "test", "tests", "idle_test", "site-packages",
    "__pycache__", ".git", ".venv", "venv",
    "node_modules", "dist", "build", "target",
}


def _iter_files(
    root: Path,
    extensions: Sequence[str],
    excludes: Iterable[str],
) -> Iterable[Path]:
    exclude_set = {e.lower() for e in excludes}
    exts = {("." + e.lstrip(".")).lower() for e in extensions}
    # Resolve the root once and reject anything whose real path
    # escapes it — stops a stray symlink inside `src` from pulling
    # files from elsewhere on disk into the corpus.
    root_resolved = root.resolve()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            continue
        if not path.is_file():
            continue
        try:
            real = path.resolve()
        except OSError:
            continue
        try:
            real.relative_to(root_resolved)
        except ValueError:
            continue
        if real.suffix.lower() not in exts:
            continue
        parts = {p.lower() for p in real.parts}
        if parts & exclude_set:
            continue
        yield path


def build_corpus_from_dir(
    src: Path,
    out: Path,
    extensions: Sequence[str] = (".py",),
    max_bytes: int = 5_000_000,
    excludes: Iterable[str] = _DEFAULT_EXCLUDES,
) -> int:
    """Concatenate matching files under `src` into `out`. Returns chars written."""
    if not src.is_dir():
        raise RuntimeError(f"{src} is not a directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with out.open("w", encoding="utf-8") as fh:
        for path in _iter_files(src, extensions, excludes):
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size > _MAX_FILE_BYTES:
                # A source file this large is almost always generated
                # output or a vendored blob; skip rather than eat the
                # memory required to read it.
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            chunk = _FILE_MARKER.format(name=path.relative_to(src).as_posix()) + text
            if total + len(chunk) > max_bytes:
                break
            fh.write(chunk)
            total += len(chunk)
    if total == 0:
        raise RuntimeError(
            f"produced an empty corpus from {src}. Check --ext matches real files "
            "and that the dir isn't entirely in the exclude list."
        )
    return total


def build_corpus_from_python_stdlib(out: Path, max_bytes: int = 5_000_000) -> int:
    """Convenience wrapper: build from this interpreter's stdlib."""
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    if not stdlib.is_dir():
        raise RuntimeError(f"could not locate Python stdlib at {stdlib}")
    return build_corpus_from_dir(stdlib, out, extensions=(".py",), max_bytes=max_bytes)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/corpus.txt")
    n = build_corpus_from_python_stdlib(out)
    print(f"Wrote {n:,} chars to {out}")
