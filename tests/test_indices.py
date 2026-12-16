from symba.indices import index_class, max_index_number, normalize_indices


def test_renumber_in_order_of_appearance():
    s = "gamma_{+%\\sigma_155,%eta_118}*gamma_{%\\sigma_155,%gam_9}"
    assert normalize_indices(s, "renumber") == "gamma_{+%\\sigma_0,%eta_1}*gamma_{%\\sigma_0,%gam_2}"


def test_class_mode_forgets_letter_choice():
    a = "gamma_{+%\\sigma_155,%eta_118,%gam_137}*e_{l_3,%gam_137}(p_3)_u"
    b = "gamma_{+%\\rho_621,%del_4,%eps_7}*e_{k_208,%eps_7}(p_3)_u"
    assert normalize_indices(a, "class") == normalize_indices(b, "class")


def test_physics_symbols_untouched():
    s = "p_2_%\\nu_145*s_12*m_mu^2/(m_e^2 + s_34 + 1/2*reg_prop)"
    out = normalize_indices(s, "class")
    for keep in ("p_2", "s_12", "s_34", "m_mu", "m_e", "reg_prop"):
        assert keep in out
    assert "LOR_0" in out


def test_none_is_identity():
    s = "gamma_{%\\sigma_155}"
    assert normalize_indices(s, "none") == s


def test_classes():
    assert index_class("%\\tau") == "LOR"
    assert index_class("%gam") == "SPI"
    assert index_class("%H") == "COL"
    assert index_class("i") == "FLD"


def test_normalization_removes_growing_numbers(rows):
    for r in rows:
        assert max_index_number(r.amplitude) > 3
        assert max_index_number(normalize_indices(r.amplitude, "renumber")) < 30
