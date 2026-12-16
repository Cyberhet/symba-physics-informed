"""Flavor abstraction: an exact symmetry used as an encoding.

In QED every charged fermion couples to the photon the same way; only its mass
and its electric charge differ. In QCD every quark couples to the gluon the
same way; only its mass differs. So e+e- -> mu+mu- and e+e- -> t tbar have the
same squared amplitude up to the name of the mass symbol (the dataset already
writes the charge as a number in the amplitude, so no information is lost).

We therefore replace each flavor by a slot (F0, F1, ...) assigned in the order
the flavors appear on the external legs p_1..p_4. The model sees one structure
instead of many flavor copies. After decoding, the slots are mapped back.

The mapping is a bijection per example, so abstraction is lossless; this is
checked by a round-trip unit test.
"""

from __future__ import annotations

import re

FLAVORS = ("mu", "tau", "tt", "e", "u", "d", "s", "c", "b", "t")  # MARTY names tau "tt"
_FLAV_ALT = "|".join(sorted(FLAVORS, key=len, reverse=True))

# A field occurrence ``mu_{`` (never ``s_12``, which has digits not a brace),
# or a mass symbol ``m_mu``.
_FIELD_RE = re.compile(rf"(?<![A-Za-z0-9_\\%])({_FLAV_ALT})(?=_\{{)")
_MASS_RE = re.compile(rf"(?<![A-Za-z0-9_])m_({_FLAV_ALT})(?![A-Za-z0-9_])")

_SLOT_FIELD_RE = re.compile(r"(?<![A-Za-z0-9_\\%])(F\d+)(?=_\{)")
_SLOT_MASS_RE = re.compile(r"(?<![A-Za-z0-9_])m_(F\d+)(?![A-Za-z0-9_])")


def build_mapping(legs: tuple[str, ...], *texts: str) -> dict[str, str]:
    """flavor -> slot, ordered by first appearance on the legs, then in the texts."""
    order: list[str] = [leg for leg in legs if leg in FLAVORS]
    for text in texts:
        for m in re.finditer(rf"{_FIELD_RE.pattern}|{_MASS_RE.pattern}", text):
            f = m.group(1) or m.group(2)
            order.append(f)
    mapping: dict[str, str] = {}
    for f in order:
        if f not in mapping:
            mapping[f] = f"F{len(mapping)}"
    return mapping


def abstract(text: str, mapping: dict[str, str]) -> str:
    text = _FIELD_RE.sub(lambda m: mapping.get(m.group(1), m.group(1)), text)
    text = _MASS_RE.sub(lambda m: "m_" + mapping.get(m.group(1), m.group(1)), text)
    return text


def deabstract(text: str, mapping: dict[str, str]) -> str:
    inverse = {v: k for k, v in mapping.items()}
    text = _SLOT_FIELD_RE.sub(lambda m: inverse.get(m.group(1), m.group(1)), text)
    text = _SLOT_MASS_RE.sub(lambda m: "m_" + inverse.get(m.group(1), m.group(1)), text)
    return text


def deabstract_symbol_names(mapping: dict[str, str]) -> dict[str, str]:
    """Symbol-level map used on SymPy expressions: m_F0 -> m_mu, ..."""
    return {f"m_{slot}": f"m_{flav}" for flav, slot in mapping.items()}
