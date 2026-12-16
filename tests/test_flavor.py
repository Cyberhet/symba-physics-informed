from symba import flavor


def test_round_trip_is_lossless(rows):
    for r in rows:
        m = flavor.build_mapping(r.legs, r.amplitude, r.squared)
        for text in (r.amplitude, r.squared):
            assert flavor.deabstract(flavor.abstract(text, m), m) == text


def test_flavor_copies_become_identical():
    a = "1/4*e^4*(16*m_e^2*m_mu^2 + 8*m_mu^2*s_12)*(m_e^2 + s_12)^(-2)"
    b = "1/4*e^4*(16*m_e^2*m_tau^2 + 8*m_tau^2*s_12)*(m_e^2 + s_12)^(-2)"
    ma = flavor.build_mapping(("e", "e", "mu", "mu"), a)
    mb = flavor.build_mapping(("e", "e", "tau", "tau"), b)
    assert flavor.abstract(a, ma) == flavor.abstract(b, mb)


def test_coupling_e_and_mandelstam_s_are_not_flavors():
    text = "e^2*s_12*s_{i_1,%gam_2}(p_1)_u*e_{j_1,%gam_3}(p_2)_v*m_s"
    m = flavor.build_mapping(("s", "e"), text)
    out = flavor.abstract(text, m)
    assert out.startswith("e^2*s_12*F0_{")   # coupling e and dot product s_12 kept
    assert "F1_{" in out and out.endswith("m_F0")
