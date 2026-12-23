"""minicoder — a tiny code-generating language model.

A ~few-million-parameter decoder-only transformer, trained character
by character on a Python corpus you assemble yourself. It learns the
shape of code (indentation, keywords, bracket matching, common
idioms) and continues a prompt. It does not "solve problems" — no
model this small can — but it produces code-shaped output you can
read, learn from, and build intuition for how larger LMs work under
the hood.

Nothing in this package reaches the network or calls an external API.
"""

from __future__ import annotations

__version__ = "0.1.0"
