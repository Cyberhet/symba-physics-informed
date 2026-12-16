from symba.data import parse_legs, parse_line
import pytest


def test_four_fields(rows):
    assert all(r.amplitude and r.squared for r in rows)


def test_legs_in_momentum_order(rows):
    assert rows[0].legs == ("mu", "mu", "e", "e")
    assert rows[2].legs == ("A", "A", "e", "e")
    assert rows[3].legs == ("u", "d", "u", "d")


def test_bad_line_raises():
    with pytest.raises(ValueError):
        parse_line("only : three : fields", "QED", "f", 0)


def test_parse_legs_qcd_braces():
    s = "Interaction:  u_{A_251,alpha_338}(X)^(*)  G_{B_1,beta_2}(X)  to  u_{C_3,gam_4}(X)  G_{D_5,del_6}(X)"
    assert parse_legs(s) == ("u", "G", "u", "G")
