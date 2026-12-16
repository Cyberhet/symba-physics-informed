"""Tokenizers and vocabularies.

Input (amplitude): a lexer that keeps physics objects whole. ``gamma``, a field
name, a momentum ``p_3``, a dot product ``s_13``, a mass ``m_e`` and a
normalized index ``LOR_0`` are single tokens; numbers are split into digits;
structural characters (``_{``, ``}``, ``,``) are kept because they say which
index belongs to which object.

Target (squared amplitude): prefix tokens from ``expr.py`` (physics-informed
pipeline) or MARTY's raw infix string lexed symbol by symbol (baseline).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = (PAD, BOS, EOS, UNK)

_AMP_RE = re.compile(
    r"(?P<conj>\^\(\*\))"
    r"|(?P<gen>T_C_\d+)"
    r"|(?P<idx>(?:LOR|SPI|COL|ADJ|FLD)_\d+|%\\?[A-Za-z]+_\d+|(?<![A-Za-z0-9])[a-z]_\d+(?=[,}]))"
    r"|(?P<sym>reg_prop|p_\d|s_\d\d|m_[A-Za-z0-9]+)"
    r"|(?P<brace>_\{)"
    r"|(?P<spinor>_[uv](?![A-Za-z0-9]))"
    r"|(?P<num>\d)"
    r"|(?P<op>[-+*/^(),}_])"
    r"|(?P<id>[A-Za-z][A-Za-z0-9]*)"
    r"|(?P<ws>\s+)"
)


def tokenize_amplitude(text: str) -> list[str]:
    out: list[str] = []
    pos = 0
    while pos < len(text):
        m = _AMP_RE.match(text, pos)
        if not m:
            raise ValueError(f"cannot tokenize amplitude near {text[pos:pos + 30]!r}")
        if m.lastgroup != "ws":
            out.append(m.group(0))
        pos = m.end()
    return out


class Vocab:
    def __init__(self, tokens: list[str]):
        self.itos = list(SPECIALS) + [t for t in tokens if t not in SPECIALS]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, sequences, min_freq: int = 1) -> "Vocab":
        counts = Counter(t for seq in sequences for t in seq)
        toks = sorted(t for t, c in counts.items() if c >= min_freq)
        return cls(toks)

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad(self) -> int:
        return self.stoi[PAD]

    @property
    def bos(self) -> int:
        return self.stoi[BOS]

    @property
    def eos(self) -> int:
        return self.stoi[EOS]

    @property
    def unk(self) -> int:
        return self.stoi[UNK]

    def encode(self, seq: list[str], add_bos_eos: bool = True) -> list[int]:
        ids = [self.stoi.get(t, self.unk) for t in seq]
        return [self.bos, *ids, self.eos] if add_bos_eos else ids

    def decode(self, ids) -> list[str]:
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos:
                break
            if i in (self.bos, self.pad):
                continue
            out.append(self.itos[i])
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos))

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text()))
