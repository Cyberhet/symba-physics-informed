"""Turn records into model examples, and split them.

One switchboard (``PrepConfig``) controls every physics-informed choice, so
each ablation is a one-line config change and all runs share the same code.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import augment, expr, flavor
from .data import Record
from .indices import normalize_indices
from .physics import coupling_order
from .tokenizer import tokenize_amplitude


@dataclass(frozen=True)
class PrepConfig:
    index_mode: str = "class"      # none | renumber | class
    flavor_abstraction: bool = True
    target: str = "prefix"         # prefix (SymPy canonical) | raw (MARTY infix)


@dataclass
class Example:
    uid: str
    theory: str
    src: list[str]
    tgt: list[str]
    legs: tuple[str, ...]
    mapping: dict[str, str] = field(default_factory=dict)   # flavor -> slot
    amp_coupling: dict[str, int] = field(default_factory=dict)
    truth_text: str = ""        # raw MARTY target (for numerical checks)
    group: str = ""             # leakage-proof group key
    perm: tuple[int, int, int, int] = (1, 2, 3, 4)
    variants: list["Example"] = field(default_factory=list)  # relabeled copies (training only)


def group_key(rec: Record) -> str:
    """Rows with the same key are the same problem up to flavor and in/out
    label swaps. They must never be split across train and test."""
    keys = []
    for perm in augment.IN_OUT_PERMS:
        legs = augment.relabel_legs(rec.legs, perm)
        sq = augment.relabel(rec.squared, perm)
        mapping = flavor.build_mapping(legs, sq)
        canon = expr.canonical_from_text(flavor.abstract(sq, mapping))
        keys.append(str(canon))
    return min(keys)


def make_example(rec: Record, cfg: PrepConfig, perm=(1, 2, 3, 4), group: str = "") -> Example:
    amp, sq, legs = rec.amplitude, rec.squared, rec.legs
    if perm != (1, 2, 3, 4):
        amp, sq = augment.relabel(amp, perm), augment.relabel(sq, perm)
        legs = augment.relabel_legs(legs, perm)
    amp = normalize_indices(amp, cfg.index_mode)
    mapping: dict[str, str] = {}
    sq_model = sq
    if cfg.flavor_abstraction:
        mapping = flavor.build_mapping(legs, amp, sq)
        amp = flavor.abstract(amp, mapping)
        sq_model = flavor.abstract(sq, mapping)
    src = tokenize_amplitude(amp)
    tgt = expr.target_tokens(sq_model) if cfg.target == "prefix" else expr.raw_target_tokens(sq_model)
    return Example(
        uid=rec.uid if perm == (1, 2, 3, 4) else f"{rec.uid}#perm{''.join(map(str, perm))}",
        theory=rec.theory, src=src, tgt=tgt, legs=legs, mapping=mapping,
        amp_coupling=coupling_order(rec.amplitude), truth_text=sq, group=group, perm=perm,
    )


# ----------------------------------------------------------------- splits ----

def random_split(n: int, seed: int, frac=(0.8, 0.1, 0.1)) -> tuple[list[int], list[int], list[int]]:
    """The split the test asks for: 80/10/10 at random over rows."""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    a = round(frac[0] * n)
    b = a + round(frac[1] * n)
    return sorted(idx[:a]), sorted(idx[a:b]), sorted(idx[b:])


def grouped_split(groups: list[str], seed: int, frac=(0.8, 0.1, 0.1)) -> tuple[list[int], list[int], list[int]]:
    """80/10/10 by rows, but every group lands wholly in one part.

    Groups are visited in a seeded random order and assigned to the part that
    is furthest below its target size, so part sizes stay close to 80/10/10.
    """
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    keys = sorted(by_group)
    random.Random(seed).shuffle(keys)
    n = len(groups)
    targets = [f * n for f in frac]
    parts: list[list[int]] = [[], [], []]
    # fill val and test first so they are never starved by large groups
    for k in keys:
        deficits = [targets[j] - len(parts[j]) for j in range(3)]
        order = sorted(range(3), key=lambda j: (-(deficits[j] / max(targets[j], 1)), j))
        parts[order[0]].extend(by_group[k])
    return sorted(parts[0]), sorted(parts[1]), sorted(parts[2])


def leakage(train_groups: set[str], eval_groups: list[str]) -> float:
    """Share of evaluation rows whose problem also appears in training."""
    if not eval_groups:
        return 0.0
    return sum(g in train_groups for g in eval_groups) / len(eval_groups)
