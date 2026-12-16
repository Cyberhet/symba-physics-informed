import pytest
import sympy as sp

from symba import expr as E


def test_prefix_round_trip(rows):
    for r in rows:
        toks = E.target_tokens(r.squared)
        assert sp.simplify(E.from_prefix(toks) - E.to_sympy(r.squared)) == 0


def test_equal_expressions_get_equal_tokens():
    a = "1/4*e^4*(16*m_e^2 + 8*s_12)*(m_e^2 + s_12)^(-2)"
    b = "e^4*(4*m_e^2 + 2*s_12)/(m_e^2 + s_12)^2"
    assert E.target_tokens(a) == E.target_tokens(b)


def test_imaginary_units_cancel():
    toks = E.target_tokens("(-2)*i*e^2*(i*e^2*m_e^2)")
    assert "I" not in toks
    assert sp.simplify(E.from_prefix(toks) - 2 * sp.Symbol("e") ** 4 * sp.Symbol("m_e") ** 2) == 0


def test_canonical_is_shorter_for_qcd(rows):
    qcd = rows[3]
    assert len(E.target_tokens(qcd.squared)) < len(E.raw_target_tokens(qcd.squared)) / 2


@pytest.mark.parametrize("bad", [["add", "s_12"], ["INT+"], ["s_12", "s_13"], ["3"]])
def test_malformed_prefix_raises(bad):
    with pytest.raises(E.PrefixParseError):
        E.from_prefix(bad)


def test_multi_digit_numbers():
    assert E.from_prefix(["mul", "INT+", "1", "4", "4", "g"]) == 144 * sp.Symbol("g")
    assert E.from_prefix(["div", "INT-", "1", "7", "INT+", "4", "8"]) == sp.Rational(-17, 48)
