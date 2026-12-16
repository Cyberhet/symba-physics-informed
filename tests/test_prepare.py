from symba.prepare import PrepConfig, group_key, grouped_split, leakage, make_example, random_split


def test_random_split_sizes_and_disjoint():
    tr, va, te = random_split(360, seed=0)
    assert (len(tr), len(va), len(te)) == (288, 36, 36)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))


def test_random_split_is_seeded():
    assert random_split(100, 3) == random_split(100, 3)
    assert random_split(100, 3) != random_split(100, 4)


def test_grouped_split_has_no_leakage():
    groups = [f"g{i % 37}" for i in range(360)]
    tr, va, te = grouped_split(groups, seed=1)
    assert len(tr) + len(va) + len(te) == 360
    train_groups = {groups[i] for i in tr}
    assert leakage(train_groups, [groups[i] for i in te]) == 0.0
    assert leakage(train_groups, [groups[i] for i in va]) == 0.0
    assert 0.6 < len(tr) / 360 < 0.9


def test_flavor_copies_share_a_group(rows):
    import dataclasses
    r = rows[0]  # mu mu -> e e
    tau = dataclasses.replace(r, squared=r.squared.replace("m_mu", "m_tau"), legs=("tau", "tau", "e", "e"))
    assert group_key(r) == group_key(tau)
    assert group_key(r) != group_key(rows[2])


def test_make_example_end_to_end(rows):
    for r in rows:
        ex = make_example(r, PrepConfig())
        assert ex.src and ex.tgt
        assert not any(t.startswith("m_") and t[2:] in ("e", "mu", "u", "d", "s") for t in ex.tgt)
        raw = make_example(r, PrepConfig(index_mode="none", flavor_abstraction=False, target="raw"))
        assert len(raw.tgt) >= len(ex.tgt)
