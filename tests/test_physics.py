import numpy as np
import sympy as sp

from symba.expr import canonical_from_text, to_sympy
from symba.physics import coupling_order, numerically_equal, physics_checks, sample_point


def test_phase_space_is_physical():
    rng = np.random.default_rng(0)
    pt = sample_point(("e", "e", "mu", "mu"), set(), rng)
    p = pt.momenta
    assert np.allclose(p[0] + p[1], p[2] + p[3])                      # momentum conservation
    for i, leg in enumerate(("e", "e", "mu", "mu")):
        assert np.isclose(pt.dot(i + 1, i + 1), pt.masses[f"m_{leg}"] ** 2)  # on shell


def test_true_targets_pass_all_checks(rows):
    for r in rows:
        res = physics_checks(canonical_from_text(r.squared), r.legs, coupling_order(r.amplitude))
        assert res.passed, (r.uid, res)


def test_textbook_ee_to_mumu():
    # massless limit of e+e- -> mu+mu-: 8 e^4 (s13 s24 + s14 s23) / (4 s12^2)  (Peskin & Schroeder 5.10)
    textbook = sp.sympify("2*e**4*(s_13*s_24 + s_14*s_23)/s_12**2")
    data = to_sympy("1/4*e^4*(8*s_14*s_23 + 8*s_13*s_24)*(s_12 + 1/2*reg_prop)^(-2)")
    assert numerically_equal(data, textbook, ("A", "A", "A", "A"))  # massless legs


def test_checks_catch_wrong_answers(rows):
    r = rows[0]
    t = canonical_from_text(r.squared)
    order = coupling_order(r.amplitude)
    assert not physics_checks(-t, r.legs, order).nonnegative
    assert not physics_checks(t * sp.Symbol("s_12"), r.legs, order).dimensionless
    assert not physics_checks(t * sp.Symbol("e") ** 2, r.legs, order).coupling
    assert not physics_checks(t * sp.I, r.legs, order).real


def test_numerical_equivalence(rows):
    for r in rows:
        assert numerically_equal(to_sympy(r.squared), canonical_from_text(r.squared), r.legs)
        assert not numerically_equal(2 * canonical_from_text(r.squared), to_sympy(r.squared), r.legs)


def test_coupling_order(rows):
    assert coupling_order(rows[0].amplitude) == {"e": 2}
    assert coupling_order(rows[3].amplitude) == {"g": 2}
