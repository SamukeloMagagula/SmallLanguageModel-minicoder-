"""Assemble a training corpus from the local Python standard library.

Walks the Python stdlib on this machine, concatenates every `.py`
file up to a size cap, separates files with a sentinel comment so
the model can learn where one file ends and the next begins.

Why the stdlib: it's on the machine already, it's uniformly good
style, it covers a broad slice of real-world Python patterns
(classes, generators, context managers, type hints), and it's
public domain — no licensing worry when checking the corpus into a
repo for others to reproduce.

If you want a different corpus (your own code, a library you like),
just produce a text file and skip this script.
"""

from __future__ import annotations

import sys
import sysconfig
from pathlib import Path


_FILE_MARKER = "\n\n# ===== file: {name} =====\n\n"


def build_corpus_from_python_stdlib(out: Path, max_bytes: int = 5_000_000) -> int:
    """Write a concatenated corpus to `out`. Returns total chars written."""
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    if not stdlib.is_dir():
        raise RuntimeError(f"could not locate Python stdlib at {stdlib}")

    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with out.open("w", encoding="utf-8") as fh:
        for py in sorted(stdlib.rglob("*.py")):
            # Skip test suites and site-packages — they're bulky and
            # noisier than the core stdlib for stylistic learning.
            parts = {p.lower() for p in py.parts}
            if any(skip in parts for skip in ("test", "tests", "idle_test", "site-packages")):
                continue
            try:
                text = py.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            chunk = _FILE_MARKER.format(name=py.relative_to(stdlib).as_posix()) + text
            if total + len(chunk) > max_bytes:
                break
            fh.write(chunk)
            total += len(chunk)
    if total == 0:
        raise RuntimeError(
            f"produced an empty corpus from {stdlib}. "
            "Point --max-bytes higher or build a corpus from a different source."
        )
    return total


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/corpus.txt")
    n = build_corpus_from_python_stdlib(out)
    print(f"Wrote {n:,} chars to {out}")
