import sympy as sp

from symba.augment import IN_OUT_PERMS, relabel, relabel_legs
from symba.expr import to_sympy


def test_swap_incoming():
    assert relabel("s_13*s_24*p_1", (2, 1, 3, 4)) == "s_23*s_14*p_2"


def test_dot_products_stay_sorted():
    assert relabel("s_14", (1, 2, 4, 3)) == "s_13"
    assert relabel("s_12", (2, 1, 3, 4)) == "s_12"


def test_strange_quark_field_untouched():
    assert relabel("s_{i_1}(p_1)", (2, 1, 3, 4)) == "s_{i_1}(p_2)"


def test_relabel_twice_is_identity(rows):
    for r in rows:
        for perm in IN_OUT_PERMS:
            assert relabel(relabel(r.squared, perm), perm) == r.squared  # all perms are involutions


def test_legs():
    assert relabel_legs(("u", "d", "u", "d"), (2, 1, 3, 4)) == ("d", "u", "u", "d")


def test_relabel_commutes_with_evaluation(rows):
    r = rows[0]
    e = to_sympy(relabel(r.squared, (2, 1, 3, 4)))
    s = {n: sp.Symbol(n) for n in ("s_13", "s_23", "s_14", "s_24")}
    swapped_back = e.xreplace({s["s_13"]: s["s_23"], s["s_23"]: s["s_13"], s["s_14"]: s["s_24"], s["s_24"]: s["s_14"]})
    assert sp.simplify(swapped_back - to_sympy(r.squared)) == 0
