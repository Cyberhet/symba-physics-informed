from symba.stats import mcnemar_exact, pair_rows, paired_bootstrap


def test_pair_rows_matches_shared_keys_only():
    a = {"r1": True, "r2": False, "r3": True}
    b = {"r2": True, "r3": True, "r4": False}
    assert pair_rows(a, b) == [(0, 1), (1, 1)]


def test_identical_models_have_zero_difference_and_p_one():
    pairs = [(1, 1)] * 20 + [(0, 0)] * 10
    bs = paired_bootstrap(pairs, n_boot=500)
    assert bs["diff"] == 0 and bs["p"] == 1.0
    assert mcnemar_exact(pairs)["p"] == 1.0


def test_clear_win_is_significant():
    pairs = [(1, 0)] * 15 + [(1, 1)] * 20 + [(0, 0)] * 5
    bs = paired_bootstrap(pairs, n_boot=2000)
    assert bs["diff"] > 0.3 and bs["ci"][0] > 0 and bs["p"] < 0.01
    mc = mcnemar_exact(pairs)
    assert mc["only_a"] == 15 and mc["only_b"] == 0
    assert abs(mc["p"] - 2 / 2 ** 15) < 1e-12


def test_mcnemar_is_symmetric():
    p1 = mcnemar_exact([(1, 0)] * 7 + [(0, 1)] * 2)["p"]
    p2 = mcnemar_exact([(1, 0)] * 2 + [(0, 1)] * 7)["p"]
    assert p1 == p2 and 0.05 < p1 < 0.2
