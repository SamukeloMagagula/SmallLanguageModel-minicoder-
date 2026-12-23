"""Tokenizers.

Two implementations behind one interface:

  - CharTokenizer: one id per character. Trivial, zero-cost to train,
    sequences are long.
  - BPETokenizer: byte-pair encoding. Learns multi-character merges
    so `import`, `def`, `return` become single tokens — each token
    carries more meaning, the context window stretches further, and
    the model stops wasting capacity on learning English spelling.

A `Tokenizer` is anything with `encode`, `decode`, `vocab_size`, and
`save/load` methods. The trainer reads a text file and produces an
encoded tensor; the model never knows which tokenizer was used.

BPE here is a minimal, dependency-free trainer. Not competitive with
SentencePiece or tiktoken on speed, but ~200 lines of pure Python
means you can read exactly what BPE does — which is the point of a
learning-oriented repo.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Protocol, Tuple


# A tokenizer looks like this to callers. Not a class hierarchy — a
# structural protocol — so a future SentencePiece wrapper can drop in
# without inheriting from anything.
class Tokenizer(Protocol):
    @property
    def vocab_size(self) -> int:
        ...

    def encode(self, text: str) -> List[int]:
        ...

    def decode(self, ids: List[int]) -> str:
        ...

    def save(self, path: Path) -> None:
        ...


def load_tokenizer(path: Path) -> Tokenizer:
    """Load whichever tokenizer kind the JSON on disk declares.

    Checkpoints carry the tokenizer file alongside; this is how
    inference reconstructs the exact same mapping without the caller
    having to know which kind was used at train time.

    Enforces a file-size cap *before* parsing so a multi-GB
    tokenizer.json cannot be json.loads'd into memory first. Any
    legitimately trained tokenizer here fits well under the cap.
    """
    try:
        size = path.stat().st_size
    except OSError as e:
        raise ValueError(f"cannot stat tokenizer at {path}: {e}") from None
    if size > _MAX_TOKENIZER_FILE_BYTES:
        raise ValueError(
            f"tokenizer file too large ({size} > {_MAX_TOKENIZER_FILE_BYTES})"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    kind = data.get("kind", "char")
    if kind == "char":
        return CharTokenizer._from_payload(data)
    if kind == "bpe":
        return BPETokenizer._from_payload(data)
    raise ValueError(f"unknown tokenizer kind {kind!r}")


# ---- char-level ----------------------------------------------------------


@dataclass
class CharTokenizer:
    """Deterministic bidirectional char↔int mapping."""

    stoi: Dict[str, int] = field(default_factory=dict)
    itos: Dict[int, str] = field(default_factory=dict)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @classmethod
    def build_from_corpus(cls, text: str) -> "CharTokenizer":
        chars = ["<UNK>"] + sorted(set(text))
        stoi = {c: i for i, c in enumerate(chars)}
        itos = {i: c for c, i in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    def encode(self, text: str) -> List[int]:
        unk = self.stoi.get("<UNK>", 0)
        return [self.stoi.get(c, unk) for c in text]

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            s = self.itos.get(int(i), "")
            out.append(s if s != "<UNK>" else "")
        return "".join(out)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"kind": "char", "stoi": self.stoi}),
            encoding="utf-8",
        )

    @classmethod
    def _from_payload(cls, data: dict) -> "CharTokenizer":
        raw = data.get("stoi") or {}
        if not isinstance(raw, dict):
            raise ValueError("stoi must be a mapping")
        if len(raw) > _MAX_CHAR_VOCAB:
            raise ValueError(f"char vocab too large ({len(raw)} > {_MAX_CHAR_VOCAB})")
        stoi: Dict[str, int] = {}
        seen_ids: set = set()
        n = len(raw)
        for k, v in raw.items():
            if not isinstance(k, str) or not isinstance(v, int):
                raise ValueError("stoi entries must be str → int")
            # Every key is either the one sentinel or a single char.
            # A multi-char key here means the file was hand-forged or
            # corrupted — a char tokenizer never produces one.
            if k != "<UNK>" and len(k) != 1:
                raise ValueError(f"stoi key must be '<UNK>' or a single char, got {k!r}")
            if not (0 <= v < n):
                raise ValueError(f"stoi id {v} out of range [0, {n})")
            if v in seen_ids:
                raise ValueError(f"stoi id {v} is used twice")
            seen_ids.add(v)
            stoi[k] = int(v)
        itos = {v: k for k, v in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    # Back-compat for callers that used the old single-kind API.
    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        tok = load_tokenizer(path)
        if not isinstance(tok, cls):
            raise TypeError(f"tokenizer at {path} is not a CharTokenizer")
        return tok


# ---- BPE -----------------------------------------------------------------

# Pretokenizer: splits on whitespace while keeping the whitespace as
# its own "word". Operating on byte-level words keeps the alphabet
# small (256 base symbols for raw bytes) and makes any input encodable
# without an UNK. Each byte-word is tokenised independently; merges
# learn common byte-pairs across the corpus.
_PRETOKEN_RE = re.compile(r"\s+|\S+", re.UNICODE)

# Hard caps on a loaded or trained BPE vocabulary. A hand-crafted
# tokenizer.json could otherwise claim merges that each concatenate
# the two previous entries, blowing token length up as 2**n — a
# decompression-bomb pattern. These caps apply at both train and
# load time so a legitimately trained tokenizer round-trips.
_MAX_MERGES = 200_000
_MAX_TOKEN_BYTES = 512
_MAX_TOTAL_VOCAB_BYTES = 32 * 1024 * 1024
# Char tokenizer: one entry per codepoint ever seen in the corpus.
# A sane limit is well under a million; this blocks a crafted json
# claiming billions of entries from pinning memory on load.
_MAX_CHAR_VOCAB = 1_000_000
# Cap on tokenizer.json before parsing. A real file is a few KB
# (char) or a few MB (BPE at a 50k vocab); 64 MiB is a safe ceiling.
_MAX_TOKENIZER_FILE_BYTES = 64 * 1024 * 1024


@dataclass
class BPETokenizer:
    """Byte-level BPE with a learned merge table.

    Vocabulary layout:
      ids 0-255 → raw bytes (always present, means any input encodes
                              without UNK)
      ids 256.. → learned merges, each the concatenation of two
                   existing vocabulary entries (as byte-strings)

    Smaller and slower than tiktoken, but understandable in a sitting.
    """

    merges: List[Tuple[int, int]] = field(default_factory=list)
    # Reverse maps for fast encode/decode without rebuilding each time.
    vocab: Dict[int, bytes] = field(default_factory=dict)
    merge_ranks: Dict[Tuple[int, int], int] = field(default_factory=dict)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    # ---- training ----

    @classmethod
    def train(cls, text: str, vocab_size: int = 2048, verbose: bool = False) -> "BPETokenizer":
        if vocab_size <= 256:
            raise ValueError("vocab_size must be > 256 (byte alphabet + at least one merge)")
        tokens_per_word: List[List[int]] = [
            list(word.encode("utf-8")) for word in _pretokenize(text)
        ]
        merges: List[Tuple[int, int]] = []
        merge_ranks: Dict[Tuple[int, int], int] = {}
        target_merges = vocab_size - 256
        for step in range(target_merges):
            pair_counts: Counter = Counter()
            for toks in tokens_per_word:
                for i in range(len(toks) - 1):
                    pair_counts[(toks[i], toks[i + 1])] += 1
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best_pair)
            merge_ranks[best_pair] = new_id
            tokens_per_word = [_merge_word(w, best_pair, new_id) for w in tokens_per_word]
            if verbose and step % 100 == 0:
                print(f"  BPE merge {step:>5}: {best_pair} → {new_id}  (count {best_count})")
        vocab = _build_vocab(merges)
        return cls(merges=merges, vocab=vocab, merge_ranks=merge_ranks)

    # ---- encode / decode ----

    def encode(self, text: str) -> List[int]:
        out: List[int] = []
        for word in _pretokenize(text):
            out.extend(self._encode_word(list(word.encode("utf-8"))))
        return out

    def _encode_word(self, byte_ids: List[int]) -> List[int]:
        """Apply merges in rank order to one pretokenised chunk."""
        if not byte_ids:
            return []
        tokens = list(byte_ids)
        while True:
            # Find the lowest-rank mergeable pair in this sequence.
            best_rank = None
            best_idx = -1
            for i in range(len(tokens) - 1):
                rank = self.merge_ranks.get((tokens[i], tokens[i + 1]))
                if rank is None:
                    continue
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_idx = i
            if best_rank is None:
                break
            tokens = (
                tokens[:best_idx]
                + [best_rank]
                + tokens[best_idx + 2:]
            )
        return tokens

    def decode(self, ids: List[int]) -> str:
        parts = [self.vocab[int(i)] for i in ids if int(i) in self.vocab]
        return b"".join(parts).decode("utf-8", errors="replace")

    # ---- persist ----

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({
                "kind": "bpe",
                "merges": self.merges,
            }),
            encoding="utf-8",
        )

    @classmethod
    def _from_payload(cls, data: dict) -> "BPETokenizer":
        raw = data.get("merges", [])
        if not isinstance(raw, list):
            raise ValueError("merges must be a list")
        if len(raw) > _MAX_MERGES:
            raise ValueError(f"too many merges ({len(raw)} > {_MAX_MERGES})")
        merges: List[Tuple[int, int]] = []
        for idx, pair in enumerate(raw):
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not all(isinstance(x, int) for x in pair)
            ):
                raise ValueError(f"merge #{idx} is not a pair of ints")
            a, b = int(pair[0]), int(pair[1])
            # Each merge must reference entries that already exist in
            # the vocab at the point it was produced — otherwise the
            # id graph is cyclic or dangling, and the concat below
            # explodes or crashes.
            if not (0 <= a < 256 + idx) or not (0 <= b < 256 + idx):
                raise ValueError(f"merge #{idx} references out-of-range ids: ({a}, {b})")
            merges.append((a, b))
        vocab = _build_vocab(merges)
        merge_ranks = {pair: 256 + idx for idx, pair in enumerate(merges)}
        return cls(merges=merges, vocab=vocab, merge_ranks=merge_ranks)


# ---- BPE helpers --------------------------------------------------------


def _pretokenize(text: str) -> Iterable[str]:
    for m in _PRETOKEN_RE.finditer(text):
        yield m.group(0)


def _merge_word(tokens: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Replace every non-overlapping occurrence of `pair` with `new_id`."""
    out: List[int] = []
    i = 0
    n = len(tokens)
    while i < n:
        if i < n - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def _build_vocab(merges: List[Tuple[int, int]]) -> Dict[int, bytes]:
    """Turn merges into an id → bytes table including the byte base.

    Enforces per-token and cumulative byte caps so a crafted
    tokenizer.json with pathological merges can't balloon memory.
    """
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    total = 256
    for idx, (a, b) in enumerate(merges):
        left = vocab.get(a)
        right = vocab.get(b)
        if left is None or right is None:
            raise ValueError(f"merge #{idx} references missing id: ({a}, {b})")
        new_len = len(left) + len(right)
        if new_len > _MAX_TOKEN_BYTES:
            raise ValueError(f"merge #{idx} produces token longer than {_MAX_TOKEN_BYTES} bytes")
        total += new_len
        if total > _MAX_TOTAL_VOCAB_BYTES:
            raise ValueError(f"vocab exceeds {_MAX_TOTAL_VOCAB_BYTES} byte budget")
        vocab[256 + idx] = left + right
    return vocab
