"""Paired significance tests for comparing two models on the same test rows.

Every comparison in the README is paired: both models are scored on exactly
the same (seed, test row) pairs, so row-level differences, not two separate
accuracies, carry the evidence.

paired_bootstrap   95% CI of the accuracy difference, resampling rows
mcnemar_exact      exact two-sided p-value from the discordant rows only

With 3 seeds a test over per-seed accuracies (e.g. Wilcoxon) has at most
8 sign patterns and can never reach p < 0.05, so tests here work on rows.
"""
from __future__ import annotations

import math
import random


def pair_rows(a: dict[str, bool], b: dict[str, bool]) -> list[tuple[int, int]]:
    """Match two {key: correct} maps on their shared keys."""
    keys = sorted(a.keys() & b.keys())
    return [(int(a[k]), int(b[k])) for k in keys]


def paired_bootstrap(pairs: list[tuple[int, int]], n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean of (a - b) with a percentile 95% CI and a two-sided bootstrap p."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "diff": float("nan"), "ci": (float("nan"), float("nan")), "p": float("nan")}
    diffs = [x - y for x, y in pairs]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    # two-sided p: how often the resampled difference falls on the other side of 0
    if obs == 0:
        p = 1.0
    else:
        other = sum(1 for d in boots if (d <= 0 if obs > 0 else d >= 0))
        p = min(1.0, 2 * (other + 1) / (n_boot + 1))
    return {"n": n, "diff": obs, "ci": (lo, hi), "p": p}


def mcnemar_exact(pairs: list[tuple[int, int]]) -> dict:
    """Exact McNemar test: b = rows only A got right, c = rows only B got right."""
    b = sum(1 for x, y in pairs if x == 1 and y == 0)
    c = sum(1 for x, y in pairs if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return {"only_a": b, "only_b": c, "p": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"only_a": b, "only_b": c, "p": min(1.0, 2 * tail)}
