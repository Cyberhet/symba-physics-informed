import sympy as sp
import torch

from symba import charge
from symba.decode import tokens_to_expr
from symba.model import ModelConfig, Seq2SeqTransformer
from symba.physics import numerically_equal
from symba.expr import to_sympy
from symba.prepare import PrepConfig, make_example
from symba.train import score_prediction

CFG = PrepConfig(charge=True)


def test_prefactor():
    assert charge.split_prefactor("-1/9*i*e^2*x") == (sp.Rational(1, 81), "i*e^2*x")
    assert charge.split_prefactor("-i*e^2*(a + b)") == (1, "i*e^2*(a + b)")
    assert charge.split_prefactor("1/2*a + b") == (1, "1/2*a + b")  # not a product: left alone


def test_scaled_target_gives_back_the_truth(rows):
    for r in (r for r in rows if r.theory == "QED"):
        ex = make_example(r, CFG)
        e = sp.Rational(ex.scale) * tokens_to_expr(ex.tgt, "prefix", ex.mapping)
        assert numerically_equal(e, to_sympy(r.squared), r.legs)
        assert score_prediction(ex.tgt, ex, "prefix")["numeq"]


def test_wrong_charge_is_scored_wrong(rows):
    r = next(r for r in rows if r.theory == "QED")
    ex = make_example(r, CFG)
    ex.scale = str(sp.Rational(ex.scale) * 4)
    e = sp.Rational(ex.scale) * tokens_to_expr(ex.tgt, "prefix", ex.mapping)
    assert not numerically_equal(e, to_sympy(r.squared), r.legs)


def test_cached_decoding_matches_full_decoding():
    torch.manual_seed(0)
    m = Seq2SeqTransformer(11, 9, 0, 0, ModelConfig(32, 4, 2, 2, 64)).eval()
    src = torch.tensor([[3, 4, 5, 6, 7], [2, 8, 0, 0, 0]])
    ys = torch.randint(1, 9, (2, 30))
    with torch.no_grad():
        mem, mask = m.encode(src)
        full, cache = m.decode(ys, mem, mask), [None, None]
        for t in range(30):
            assert torch.allclose(m.step(ys[:, t], t, cache, mem, mask), full[:, t], atol=1e-5)


def test_process_tokens_follow_the_relabeling(rows):
    r = next(r for r in rows if r.theory == "QED")
    cfg = PrepConfig(charge=True, process=True)
    ex = make_example(r, cfg)
    plain = make_example(r, CFG)
    assert ex.src[0] == "<in>" and ex.src[7:] == plain.src and ex.tgt == plain.tgt


def test_rare_types_get_more_weight(rows):
    from symba.train import balance_weights
    a, b = make_example(rows[0], PrepConfig()), make_example(rows[0], PrepConfig())
    b.tgt = ["other"]
    w = balance_weights([a, a, a, a, b])
    assert w[0] == 0.5 and w[4] == 1.0
