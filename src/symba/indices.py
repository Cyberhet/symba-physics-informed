"""Dummy-index normalization.

MARTY numbers every contracted index with a global counter, so the same
structure appears as ``%\\sigma_155`` in one line and ``%\\rho_621`` in another.
The numbers carry no physics: a contracted (dummy) index can be renamed freely.

Three modes, used in the ablation:

* ``none``     keep the raw names (the numbers keep growing with the dataset).
* ``renumber`` keep the base name, renumber in order of first appearance
               (``%\\sigma_155`` -> ``%\\sigma_0``). This is what Task 1.2 asks for.
* ``class``    also replace the base name by its index type, because which Greek
               letter MARTY picked is arbitrary too (``%\\sigma_155`` and
               ``%\\rho_621`` both become ``LOR_0``). Types:
               LOR  Lorentz index       (``%\\sigma``, ``%\\nu``, ...)
               SPI  Dirac spinor index  (``%gam``, ``%eta``, ``%del``, ...)
               COL  colour index, fundamental (``%A`` ... ``%H``)
               ADJ  colour index, adjoint     (``%a`` ... ``%h``, one lower-case letter)
               FLD  field label         (``i``, ``j``, ``k``, ``l`` on a field)
"""

from __future__ import annotations

import re

MODES = ("none", "renumber", "class")

# A name followed by _<digits>, not glued to a preceding letter, digit or backslash.
_INDEX_RE = re.compile(r"(?<![A-Za-z0-9\\])(%?\\?[A-Za-z]+)_(\d+)")

# Names with a numeric suffix that are physics, not dummy indices.
# ``C`` only occurs inside the SU(3) generator name ``T_C_10``.
_KEEP = {"p", "s", "X", "V", "C"}


def index_class(base: str) -> str:
    if base.startswith("%\\"):
        return "LOR"
    if base.startswith("%"):
        name = base[1:]
        if name[:1].isupper():
            return "COL"
        return "ADJ" if len(name) == 1 else "SPI"
    if len(base) == 1 and base.islower():
        return "FLD"
    return base


def normalize_indices(expr: str, mode: str = "class") -> str:
    """Rename dummy indices in one expression, in order of first appearance."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    if mode == "none":
        return expr

    mapping: dict[str, str] = {}
    counters: dict[str, int] = {}

    def repl(m: re.Match) -> str:
        base, num = m.group(1), m.group(2)
        if base in _KEEP:
            return m.group(0)
        key = f"{base}_{num}"
        if key not in mapping:
            label = base if mode == "renumber" else index_class(base)
            counter_key = "__all__" if mode == "renumber" else label
            k = counters.get(counter_key, 0)
            counters[counter_key] = k + 1
            mapping[key] = f"{label}_{k}"
        return mapping[key]

    return _INDEX_RE.sub(repl, expr)


def max_index_number(expr: str) -> int:
    """Largest numeric index suffix (used to show why normalization is needed)."""
    nums = [int(m.group(2)) for m in _INDEX_RE.finditer(expr) if m.group(1) not in _KEEP]
    return max(nums, default=-1)
