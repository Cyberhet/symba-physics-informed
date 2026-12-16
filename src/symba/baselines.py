"""Nearest-neighbour retrieval baseline.

For each test amplitude, find the most similar training amplitude (cosine
similarity of token 1-3-gram counts) and return that row's squared amplitude.
No learning at all. If a neural model cannot beat this, it has only learned to
look things up. It is also the clearest way to show split leakage: on a
random split retrieval scores high because near-copies of test rows sit in
training.
"""

from __future__ import annotations

import math
from collections import Counter

from .prepare import Example


def _ngrams(tokens: list[str], n_max: int = 3) -> Counter:
    c: Counter = Counter()
    for n in range(1, n_max + 1):
        for i in range(len(tokens) - n + 1):
            c[tuple(tokens[i:i + n])] += 1
    return c


def _cosine(a: Counter, b: Counter, na: float, nb: float) -> float:
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    return dot / (na * nb) if na and nb else 0.0


class NearestNeighbour:
    def __init__(self, train: list[Example]):
        self.train = train
        self.vecs = [_ngrams(ex.src) for ex in train]
        self.norms = [math.sqrt(sum(v * v for v in c.values())) for c in self.vecs]

    def predict(self, ex: Example) -> list[str]:
        q = _ngrams(ex.src)
        nq = math.sqrt(sum(v * v for v in q.values()))
        best = max(range(len(self.train)), key=lambda i: _cosine(q, self.vecs[i], nq, self.norms[i]))
        return self.train[best].tgt
