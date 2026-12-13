"""Character-level tokeniser.

A character-level tokeniser maps every distinct character in the training text to
an integer. It is the smallest tokeniser that still works: no subword merges, no
vocabulary file to download, nothing to train. For a 1.1 MB play script it gives
65 tokens, which is why the embedding table in this repo is tiny.
"""

from __future__ import annotations

import json
from typing import Iterable, List

import numpy as np


class CharTokenizer:
    """Maps characters <-> integer ids, in sorted order so ids are stable."""

    def __init__(self, chars: Iterable[str]) -> None:
        self.chars: List[str] = sorted(set(chars))
        if not self.chars:
            raise ValueError("cannot build a tokeniser from an empty vocabulary")
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(text)

    @classmethod
    def from_file(cls, path: str) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_text(fh.read())

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> np.ndarray:
        """str -> int64 array of shape (len(text),)."""
        try:
            return np.array([self.stoi[c] for c in text], dtype=np.int64)
        except KeyError as exc:  # pragma: no cover - defensive
            raise ValueError(f"character {exc.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids: Iterable[int]) -> str:
        """int array -> str."""
        return "".join(self.itos[int(i)] for i in ids)

    def to_dict(self) -> dict:
        return {"type": "char", "chars": self.chars}

    @classmethod
    def from_dict(cls, payload: dict) -> "CharTokenizer":
        if payload.get("type") != "char":
            raise ValueError("unsupported tokeniser payload")
        return cls(payload["chars"])

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh)


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def train_val_split(ids: np.ndarray, val_fraction: float = 0.1):
    """Split a token stream into (train, val). The val split is the tail of the file."""
    n = int(len(ids) * (1.0 - val_fraction))
    return ids[:n], ids[n:]
