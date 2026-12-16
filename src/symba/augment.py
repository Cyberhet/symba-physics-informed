"""Momentum-label permutation (exact data augmentation).

The squared amplitude is a function of the external momenta. Renaming the
labels p_1 <-> p_2 (both incoming) and/or p_3 <-> p_4 (both outgoing) in the
input AND the target gives another correct (input, target) pair: it is the
same equation with renamed variables. Dot products follow automatically:
s_13 -> s_23 under p_1 <-> p_2, and s_ij is symmetric so we always write i<j.

We only use the permutations that keep incoming momenta incoming and
outgoing momenta outgoing, so the sign conventions of the dataset (and of the
physics checker) stay valid.
"""

from __future__ import annotations

import re

IN_OUT_PERMS: tuple[tuple[int, int, int, int], ...] = (
    (1, 2, 3, 4),
    (2, 1, 3, 4),
    (1, 2, 4, 3),
    (2, 1, 4, 3),
)

_P_RE = re.compile(r"(?<![A-Za-z0-9])p_([1-4])(?![0-9])")
_S_RE = re.compile(r"(?<![A-Za-z0-9])s_([1-4])([1-4])(?![0-9])")


def relabel(text: str, perm: tuple[int, int, int, int]) -> str:
    """Apply label map i -> perm[i-1] to every p_i and s_ij in ``text``."""
    def p_sub(m: re.Match) -> str:
        return f"p_{perm[int(m.group(1)) - 1]}"

    def s_sub(m: re.Match) -> str:
        a, b = perm[int(m.group(1)) - 1], perm[int(m.group(2)) - 1]
        a, b = min(a, b), max(a, b)
        return f"s_{a}{b}"

    return _S_RE.sub(s_sub, _P_RE.sub(p_sub, text))


def relabel_legs(legs: tuple[str, ...], perm: tuple[int, int, int, int]) -> tuple[str, ...]:
    """Leg particle names after relabeling: new label perm[i] carries old leg i."""
    if len(legs) != 4:
        return legs
    out = [""] * 4
    for old, new in enumerate(perm):
        out[new - 1] = legs[old]
    return tuple(out)
