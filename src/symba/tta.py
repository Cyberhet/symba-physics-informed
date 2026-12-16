"""Symmetry-vote decoding: test-time use of the exact relabeling symmetry.

The squared amplitude must not depend on how the two incoming (or the two
outgoing) momenta are labeled. So we ask the model the same question four
times, once per relabeling p_1<->p_2 / p_3<->p_4 of the input, map every beam
candidate back to the original labels, and group candidates that are the same
expression numerically. A correct answer tends to come back under several
relabelings; a lucky or broken one usually does not.

Ranking of the groups: fewest failed physics checks first, then the number
of relabelings that produced the group, then the best length-normalised
log-probability in it. No ground truth is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sympy as sp
import torch

from . import augment
from .decode import PrefixGrammar, beam_search, tokens_to_expr
from .physics import coupling_order, numerically_equal, physics_checks
from .prepare import make_example

_SYM = sp.Symbol


def relabel_expr(e: sp.Expr, perm: tuple[int, int, int, int]) -> sp.Expr:
    """Apply label map i -> perm[i-1] to every p_i and s_ij symbol of a SymPy expression."""
    sub = {}
    for s in e.free_symbols:
        name = s.name
        new = augment.relabel(name, perm)
        if new != name:
            sub[s] = _SYM(new, **s.assumptions0)
    return e.xreplace(sub)


def inverse(perm: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    inv = [0] * 4
    for i, p in enumerate(perm):
        inv[p - 1] = i + 1
    return tuple(inv)


@dataclass
class Group:
    expr: sp.Expr
    perms: set = field(default_factory=set)
    best_score: float = float("-inf")
    n_failed: int = 0


def symmetry_vote(model, rec, prep, sv, tv, max_len: int, beam: int = 5, grammar: bool = True,
                  perms=augment.IN_OUT_PERMS) -> tuple[sp.Expr | None, list[Group]]:
    device = next(model.parameters()).device
    g = PrefixGrammar(tv) if grammar else None
    legs = rec.legs
    amp_coupling = coupling_order(rec.amplitude)
    groups: list[Group] = []
    for perm in perms:
        ex = make_example(rec, prep, perm)
        src = torch.tensor([sv.encode(ex.src)], device=device)
        with torch.no_grad():
            cands = beam_search(model, src, tv, max_len, beam, g)
        back = inverse(perm)
        for c in cands:
            e = tokens_to_expr(c.tokens, prep.target, ex.mapping)
            if e is None:
                continue
            e = relabel_expr(e, back) * sp.Rational(ex.scale)
            for grp in groups:
                if numerically_equal(e, grp.expr, legs):
                    break
            else:
                grp = Group(expr=e, n_failed=physics_checks(e, legs, amp_coupling).n_failed)
                groups.append(grp)
            grp.perms.add(perm)
            grp.best_score = max(grp.best_score, c.score)
    if not groups:
        return None, groups
    groups.sort(key=lambda gr: (gr.n_failed, -len(gr.perms), -gr.best_score))
    return groups[0].expr, groups
