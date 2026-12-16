import sympy as sp

from symba import augment
from symba.tta import inverse, relabel_expr


def test_relabel_expr_matches_string_relabel():
    s12, s13, s24, m = sp.symbols("s_12 s_13 s_24 m_e")
    e = s13 * s24 / s12 ** 2 + m ** 2
    perm = (2, 1, 3, 4)
    out = relabel_expr(e, perm)
    s23, s14 = sp.symbols("s_23 s_14")
    assert sp.simplify(out - (s23 * s14 / s12 ** 2 + m ** 2)) == 0
    assert augment.relabel("s_13*s_24", perm) == "s_23*s_14"


def test_inverse_round_trip_for_all_perms():
    s13, s24 = sp.symbols("s_13 s_24")
    e = s13 + 2 * s24
    for perm in augment.IN_OUT_PERMS:
        assert relabel_expr(relabel_expr(e, perm), inverse(perm)) == e
