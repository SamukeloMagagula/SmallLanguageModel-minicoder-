"""Character-level tokenizer.

Character tokenisation keeps everything simple: no BPE merges, no
special-token bookkeeping, a vocabulary of ~100 bytes for typical
Python source. The trade-off is a longer sequence per line of code,
but at this model scale it's the right call — a BPE tokenizer with
a trained vocab adds complexity (regex splitter, merge list, special
tokens) that distracts from the model code itself.

`build_from_corpus` reads the training text, collects every unique
character, and freezes the mapping. The result is saved alongside
the model checkpoint so inference uses the same mapping.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class CharTokenizer:
    """Deterministic bidirectional char↔int mapping.

    `UNK` covers any character seen at inference time that wasn't in
    the training corpus. Without it, running the model on input that
    happens to contain, say, a tab the corpus never had would crash.
    """

    stoi: Dict[str, int] = field(default_factory=dict)
    itos: Dict[int, str] = field(default_factory=dict)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @classmethod
    def build_from_corpus(cls, text: str) -> "CharTokenizer":
        # Reserve id 0 for UNK so the ids assigned to real chars are
        # stable even if the corpus changes slightly across runs.
        chars = ["<UNK>"] + sorted(set(text))
        stoi = {c: i for i, c in enumerate(chars)}
        itos = {i: c for c, i in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    def encode(self, text: str) -> List[int]:
        unk = self.stoi.get("<UNK>", 0)
        return [self.stoi.get(c, unk) for c in text]

    def decode(self, ids: List[int]) -> str:
        # Join with "" because itos maps each id back to its single-
        # character string; "<UNK>" is longer but that's fine when
        # the model emits it.
        out = []
        for i in ids:
            s = self.itos.get(int(i), "")
            out.append(s if s != "<UNK>" else "")
        return "".join(out)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stoi": self.stoi,
            # itos keys are ints in memory but JSON keys must be
            # strings. Only one direction needs persisting; itos is
            # rebuilt from stoi on load.
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        stoi = {k: int(v) for k, v in data["stoi"].items()}
        itos = {v: k for k, v in stoi.items()}
        return cls(stoi=stoi, itos=itos)
