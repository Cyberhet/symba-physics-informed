"""Squared-amplitude expressions: parsing, canonical form, prefix tokens.

MARTY writes squared amplitudes unsimplified. The same quantity can appear in
many textual forms (QCD lines contain nested ``i*g^2*(i*g^2*...)`` products), so
an exact-match metric on raw strings punishes correct answers and a model has to
learn MARTY's arbitrary bracketing. We therefore:

1. parse the string with SymPy,
2. put it in a canonical form  N / D  with N expanded and D factored,
3. serialise the expression tree in prefix (Polish) notation.

Prefix needs no brackets, every operator has a fixed arity (2), and a sequence
is a valid expression exactly when a simple counter reaches zero. That makes
grammar-constrained decoding trivial (see ``decode.py``).

Integers are written as a sign token followed by single digits, so the
vocabulary stays small and the model can produce numbers it never saw whole.
"""

from __future__ import annotations

import re
from functools import lru_cache

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

BINARY_OPS = ("add", "mul", "pow", "div")
SIGNS = ("INT+", "INT-")
DIGITS = tuple(str(d) for d in range(10))
IMAG = "I"
MAX_DIGITS = 6  # longest integer in any canonical target has 3 digits

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def to_sympy(text: str) -> sp.Expr:
    """Parse a MARTY expression string into SymPy (``i`` is the imaginary unit)."""
    src = text.replace("^", "**")
    names = set(_IDENT_RE.findall(src))
    local = {n: sp.Symbol(n) for n in names}
    local["i"] = sp.I
    return parse_expr(src, local_dict=local, evaluate=True)


def canonical(expr: sp.Expr) -> sp.Expr:
    """c * N / D: one rational constant, common factors (e^4, g^4) pulled out of
    the expanded numerator, denominator factored into primitive factors.

    Deterministic for equal inputs, and it reads like a physicist would write
    it: overall constant, coupling power, polynomial in s_ij and masses, then
    propagators.
    """
    expr = sp.cancel(sp.together(expr))
    num, den = sp.fraction(expr)
    c_num, num = sp.expand(num).as_content_primitive()
    c_den, den = sp.factor(den).as_content_primitive()
    num = sp.factor_terms(num)
    coeff = sp.Rational(c_num) / sp.Rational(c_den)
    factors = [coeff] if coeff != 1 else []
    factors += list(num.args) if isinstance(num, sp.Mul) else [num]
    if den != 1:
        dens = list(den.args) if isinstance(den, sp.Mul) else [den]
        factors += [sp.Pow(d, -1) for d in dens]
    return sp.Mul(*factors)


@lru_cache(maxsize=None)
def canonical_from_text(text: str) -> sp.Expr:
    return canonical(to_sympy(text))


# ---------------------------------------------------------------- prefix ----

def _int_tokens(n: int) -> list[str]:
    return ["INT-" if n < 0 else "INT+", *str(abs(n))]


def to_prefix(expr: sp.Expr) -> list[str]:
    """Serialise a SymPy expression to prefix tokens with binary operators."""
    if isinstance(expr, sp.Integer):
        return _int_tokens(int(expr))
    if isinstance(expr, sp.Rational):
        return ["div", *_int_tokens(int(expr.p)), *_int_tokens(int(expr.q))]
    if expr is sp.I:
        return [IMAG]
    if isinstance(expr, sp.Symbol):
        return [expr.name]
    if isinstance(expr, (sp.Add, sp.Mul)):
        op = "add" if isinstance(expr, sp.Add) else "mul"
        args = list(expr.args)
        out: list[str] = []
        for a in args[:-1]:
            out.append(op)
            out.extend(to_prefix(a))
        out.extend(to_prefix(args[-1]))
        return out
    if isinstance(expr, sp.Pow):
        return ["pow", *to_prefix(expr.base), *to_prefix(expr.exp)]
    raise ValueError(f"unsupported node {type(expr).__name__}: {expr}")


class PrefixParseError(ValueError):
    pass


def from_prefix(tokens: list[str]) -> sp.Expr:
    """Inverse of :func:`to_prefix`. Raises PrefixParseError on malformed input."""
    pos = 0

    def parse() -> sp.Expr:
        nonlocal pos
        if pos >= len(tokens):
            raise PrefixParseError("unexpected end of sequence")
        tok = tokens[pos]
        pos += 1
        if tok in BINARY_OPS:
            a = parse()
            b = parse()
            if tok == "add":
                return sp.Add(a, b)
            if tok == "mul":
                return sp.Mul(a, b)
            if tok == "pow":
                if b.is_Integer and abs(int(b)) > 12:
                    raise PrefixParseError("exponent out of range")
                return sp.Pow(a, b)
            if b == 0:
                raise PrefixParseError("division by zero")
            return sp.Rational(a, b) if (a.is_Integer and b.is_Integer) else a / b
        if tok in SIGNS:
            start = pos
            while pos < len(tokens) and tokens[pos] in DIGITS:
                pos += 1
            if pos == start:
                raise PrefixParseError("sign token without digits")
            if pos - start > MAX_DIGITS:
                raise PrefixParseError("number too long")
            n = int("".join(tokens[start:pos]))
            return sp.Integer(-n if tok == "INT-" else n)
        if tok == IMAG:
            return sp.I
        if tok in DIGITS:
            raise PrefixParseError("digit outside a number")
        return sp.Symbol(tok)

    expr = parse()
    if pos != len(tokens):
        raise PrefixParseError(f"{len(tokens) - pos} trailing tokens")
    return expr


def target_tokens(text: str) -> list[str]:
    return to_prefix(canonical_from_text(text))


def raw_target_tokens(text: str) -> list[str]:
    """Baseline tokenization: MARTY's infix string, symbol by symbol, no SymPy."""
    return lex_infix(text)


_INFIX_RE = re.compile(
    r"(?P<sym>reg_prop|[sp]_\d+|m_[A-Za-z0-9]+)"
    r"|(?P<num>\d)"
    r"|(?P<op>[-+*/^(),])"
    r"|(?P<id>[A-Za-z]+)"
    r"|(?P<ws>\s+)"
)


def lex_infix(text: str) -> list[str]:
    out = []
    pos = 0
    while pos < len(text):
        m = _INFIX_RE.match(text, pos)
        if not m:
            raise ValueError(f"cannot lex {text[pos:pos + 20]!r}")
        if m.lastgroup != "ws":
            out.append(m.group(0))
        pos = m.end()
    return out
