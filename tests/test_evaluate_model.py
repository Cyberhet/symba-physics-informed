import random

import torch

from symba.evaluate import summarize, wilson
from symba.model import ModelConfig, Seq2SeqTransformer


def test_wilson_bounds():
    lo, hi = wilson(35, 36)
    assert 0.8 < lo < 0.97 < hi <= 1.0
    assert wilson(0, 0) == (0.0, 0.0)


def test_summarize():
    rows = [{"exact": True, "numeq": True, "valid": True, "physics_ok": True, "token_acc": 1.0},
            {"exact": False, "numeq": True, "valid": True, "physics_ok": False, "token_acc": 0.5}]
    s = summarize(rows)
    assert s["exact"] == 0.5 and s["numeq"] == 1.0 and s["token_acc"] == 0.75


def test_model_shapes_and_overfit_tiny_batch():
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=32, n_heads=2, n_enc=1, n_dec=1, d_ff=64, dropout=0.0, max_len=64)
    m = Seq2SeqTransformer(20, 15, 0, 0, cfg)
    src = torch.randint(4, 20, (4, 10))
    tgt = torch.cat([torch.full((4, 1), 1), torch.randint(4, 15, (4, 6)), torch.full((4, 1), 2)], 1)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(200):
        logits = m(src, tgt[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 15), tgt[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    assert logits.shape == (4, 7, 15)
    assert loss.item() < 0.05   # the model can memorise -> training loop is wired correctly
