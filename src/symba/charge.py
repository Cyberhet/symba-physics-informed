"""Charge-factor symmetry: if M = c * A then |M|^2 = c^2 * |A|^2, exactly.

MARTY writes the product of the electric charges as a number in front of the
amplitude (``-1/9*i*e^2*...``). We cut |c| off the input, train on |A|^2, and
multiply the prediction by c^2 afterwards. c is read from the INPUT only, so this
also works on a problem whose answer is unknown.

QED only. A QCD row lists one colour term of the amplitude while its target sums
over colour, so the number in front is not an overall factor there.
"""

from __future__ import annotations

import re

import sympy as sp

from . import expr

_PREFACTOR = re.compile(r"^-?(?:(\d+)(?:/(\d+))?\*)?")


def is_product(text: str) -> bool:
    """True if there is no + or - outside brackets, so the number multiplies everything."""
    depth = 0
    for ch in text:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        elif ch in "+-" and depth == 0:
            return False
    return depth == 0


def split_prefactor(amplitude: str) -> tuple[sp.Rational, str]:
    """``-1/9*i*e^2*...`` -> (1/81, ``i*e^2*...``): c^2 and the amplitude without c."""
    m = _PREFACTOR.match(amplitude)
    body = amplitude[m.end():]
    if not body or not is_product(body):
        return sp.Integer(1), amplitude
    c = sp.Rational(int(m.group(1) or 1), int(m.group(2) or 1))
    return c**2, body


def target_tokens(squared: str, c2: sp.Rational) -> list[str]:
    return expr.to_prefix(expr.canonical(expr.canonical_from_text(squared) / c2))
