from types import SimpleNamespace

import torch

from symba.decode import PrefixGrammar, tokens_to_expr
from symba.tokenizer import Vocab


def _vocab():
    return Vocab(["add", "mul", "pow", "div", "INT+", "INT-", *"0123456789", "s_12", "e", "m_F0"])


def _walk(g, v, toks):
    st = g.initial()
    for t in toks:
        assert g.allowed(st)[v.stoi[t]], (t, st)
        st = g.step(st, v.stoi[t])
    return st


def test_grammar_accepts_valid_and_then_only_eos():
    v = _vocab()
    g = PrefixGrammar(v)
    st = _walk(g, v, ["mul", "INT+", "1", "6", "pow", "e", "INT+", "4"])
    allowed = g.allowed(st)
    assert allowed[v.eos] and allowed[v.stoi["3"]]           # may extend the last number or stop
    assert not allowed[v.stoi["s_12"]]


def test_grammar_blocks_early_eos_and_bare_sign():
    v = _vocab()
    g = PrefixGrammar(v)
    st = _walk(g, v, ["add", "s_12"])
    assert not g.allowed(st)[v.eos]
    st = _walk(g, v, ["add", "s_12", "INT-"])
    assert g.allowed(st).sum() == 10 and not g.allowed(st)[v.eos]


def test_tokens_to_expr_deabstracts():
    e = tokens_to_expr(["mul", "e", "m_F0"], "prefix", {"mu": "F0"})
    assert str(e) == "e*m_mu"
    assert tokens_to_expr(["add", "e"], "prefix", {}) is None


class _ScriptedModel(torch.nn.Module):
    """Fake seq2seq model whose next-token distribution depends only on the prefix.
    Short outputs `e` and `e s_12` finish first; the long output `mul e e` is far more
    likely per token, like a long correct amplitude. A beam that stops as soon as it
    has `beam` finished outputs never sees the long one."""

    TABLE = {
        (): {"e": 0.6, "mul": 0.4},
        ("e",): {"<eos>": 0.6, "s_12": 0.4},
        ("e", "s_12"): {"<eos>": 0.999},
        ("mul",): {"e": 0.999},
        ("mul", "e"): {"e": 0.999},
        ("mul", "e", "e"): {"<eos>": 0.999},
    }

    def __init__(self, v):
        super().__init__()
        self.v = v
        self.cfg = SimpleNamespace(n_dec=1)

    def encode(self, src):
        return torch.zeros(1, 1, 1), torch.zeros(1, 1, dtype=torch.bool)

    def step(self, last, t, cache, memory, src_mask):
        cache[0] = last.unsqueeze(1) if cache[0] is None else torch.cat([cache[0], last.unsqueeze(1)], 1)
        return self.decode(cache[0], memory, src_mask)[:, -1]

    def decode(self, ys, memory, src_mask):
        rows = []
        for row in ys.tolist():
            key = tuple(self.v.itos[i] for i in row[1:])
            logits = torch.full((len(self.v.itos),), -30.0)
            for tok, pr in self.TABLE.get(key, {}).items():
                logits[self.v.stoi[tok]] = float(torch.log(torch.tensor(pr)))
            rows.append(logits)
        return torch.stack(rows).unsqueeze(1)


def test_beam_does_not_stop_at_first_short_finishes():
    from symba.decode import beam_search
    v = _vocab()
    cands = beam_search(_ScriptedModel(v), torch.zeros(1, 1, dtype=torch.long), v, max_len=8, beam=2)
    assert cands[0].tokens == ["mul", "e", "e"]
