"""Decoding: greedy, beam search, grammar constraint and physics reranking.

* Grammar constraint (prefix targets only). Every operator is binary, so a
  counter of "open slots" tells which tokens can come next. The decoder can
  only ever emit a well-formed expression.
* Physics reranking. Beam search keeps the K most likely candidates. Each one
  is checked with the truth-free checks of ``physics.py`` (real, non-negative,
  dimensionless, right coupling order); the most likely candidate that passes
  the most checks wins. The true answer is never used.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp
import torch

from . import expr as E
from .physics import physics_checks
from .tokenizer import SPECIALS, Vocab


class PrefixGrammar:
    """Allowed-next-token masks for prefix expressions with binary operators."""

    def __init__(self, vocab: Vocab):
        self.vocab = vocab
        n = len(vocab)
        idx = vocab.stoi
        self.ops = [idx[t] for t in E.BINARY_OPS if t in idx]
        self.signs = [idx[t] for t in E.SIGNS if t in idx]
        self.digits = [idx[t] for t in E.DIGITS if t in idx]
        self.leaves = [i for t, i in idx.items() if t not in SPECIALS and t not in E.BINARY_OPS
                       and t not in E.SIGNS and t not in E.DIGITS]
        self.starters = torch.zeros(n, dtype=torch.bool)
        self.starters[self.ops + self.signs + self.leaves] = True
        self.digit_mask = torch.zeros(n, dtype=torch.bool)
        self.digit_mask[self.digits] = True
        self.eos_mask = torch.zeros(n, dtype=torch.bool)
        self.eos_mask[vocab.eos] = True

    @staticmethod
    def initial() -> tuple[int, int]:
        # (open slots, number state: 0 = not in number, 1 = need a digit, 2 = inside digits)
        return (1, 0)

    def step(self, state: tuple[int, int], tok: int) -> tuple[int, int]:
        need, num = state
        t = self.vocab.itos[tok]
        if t in E.DIGITS:
            return (need, 2)
        if t in E.SIGNS:
            return (need - 1, 1)
        if t in E.BINARY_OPS:
            return (need + 1, 0)
        return (need - 1, 0)

    def allowed(self, state: tuple[int, int]) -> torch.Tensor:
        need, num = state
        if num == 1:
            return self.digit_mask
        mask = self.digit_mask.clone() if num == 2 else torch.zeros_like(self.digit_mask)
        if need > 0:
            mask |= self.starters
        else:
            mask |= self.eos_mask
        return mask


@dataclass
class Candidate:
    tokens: list[str]
    logprob: float

    @property
    def score(self) -> float:  # length-normalised log-probability
        return self.logprob / max(len(self.tokens) + 1, 1)


@torch.no_grad()
def greedy(model, src: torch.Tensor, tgt_vocab: Vocab, max_len: int, grammar: PrefixGrammar | None = None) -> list[list[str]]:
    model.eval()
    memory, src_mask = model.encode(src)
    b = src.size(0)
    ys = torch.full((b, 1), tgt_vocab.bos, dtype=torch.long, device=src.device)
    states = [PrefixGrammar.initial()] * b
    done = torch.zeros(b, dtype=torch.bool, device=src.device)
    cache = [None] * model.cfg.n_dec
    for t in range(max_len):
        logits = model.step(ys[:, -1], t, cache, memory, src_mask)
        if grammar is not None:
            masks = torch.stack([grammar.allowed(s) for s in states]).to(logits.device)
            logits = logits.masked_fill(~masks, float("-inf"))
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, tgt_vocab.pad), nxt)
        ys = torch.cat([ys, nxt.unsqueeze(1)], 1)
        if grammar is not None:
            states = [s if d else grammar.step(s, int(t)) for s, t, d in zip(states, nxt, done)]
        done |= nxt == tgt_vocab.eos
        if bool(done.all()):
            break
    return [tgt_vocab.decode(row[1:]) for row in ys]


@torch.no_grad()
def beam_search(model, src: torch.Tensor, tgt_vocab: Vocab, max_len: int, beam: int = 5,
                grammar: PrefixGrammar | None = None) -> list[Candidate]:
    """Beam search for ONE source sequence (src shape (1, L)). Returns finished beams, best first."""
    model.eval()
    memory, src_mask = model.encode(src)
    beams = [([tgt_vocab.bos], 0.0, PrefixGrammar.initial())]
    finished: list[Candidate] = []
    cache, parents = [None] * model.cfg.n_dec, [0]
    for t in range(max_len):
        if not beams:
            break
        last = torch.tensor([b[0][-1] for b in beams], dtype=torch.long, device=src.device)
        if t > 0:
            cache = [c[parents] for c in cache]
        mem, mask = memory.expand(len(beams), -1, -1), src_mask.expand(len(beams), -1)
        logits = model.step(last, t, cache, mem, mask)
        if grammar is not None:
            masks = torch.stack([grammar.allowed(b[2]) for b in beams]).to(logits.device)
            logits = logits.masked_fill(~masks, float("-inf"))
        logp = torch.log_softmax(logits, -1)
        top_lp, top_ix = logp.topk(min(beam, logp.size(-1)), dim=-1)
        pool = []
        for bi, (seq, lp, st) in enumerate(beams):
            for lp_tok, tok in zip(top_lp[bi].tolist(), top_ix[bi].tolist()):
                if lp_tok == float("-inf"):
                    continue
                pool.append((seq + [tok], lp + lp_tok, st, tok, bi))
        pool.sort(key=lambda x: x[1], reverse=True)
        beams, parents = [], []
        for seq, lp, st, tok, bi in pool:
            if tok == tgt_vocab.eos:
                finished.append(Candidate(tgt_vocab.decode(seq[1:]), lp))
            else:
                new_state = grammar.step(st, tok) if grammar is not None else st
                beams.append((seq, lp, new_state))
                parents.append(bi)
            if len(beams) >= beam:
                break
        # Stop only when no live hypothesis can still beat the worst kept finished one.
        # (Stopping at the first `beam` finished hypotheses favours short outputs:
        # they finish first and have the larger raw log-probability.)
        if len(finished) >= beam:
            finished.sort(key=lambda c: c.score, reverse=True)
            finished = finished[:beam]
            if all(lp / len(seq) < finished[-1].score for seq, lp, _ in beams):
                break
    if not finished:  # fall back to unfinished beams
        finished = [Candidate(tgt_vocab.decode(s[1:]), lp) for s, lp, _ in beams]
    finished.sort(key=lambda c: c.score, reverse=True)
    return finished[:beam]


def tokens_to_expr(tokens: list[str], target_mode: str, mapping: dict[str, str]) -> sp.Expr | None:
    """Model output -> SymPy expression in real flavor names (None if malformed)."""
    try:
        if target_mode == "prefix":
            e = E.from_prefix(tokens)
        else:
            e = E.to_sympy("".join(tokens))
    except Exception:
        return None
    if mapping:
        inv = {sp.Symbol(f"m_{slot}"): sp.Symbol(f"m_{flav}") for flav, slot in mapping.items()}
        e = e.xreplace(inv)
    return e


def physics_rerank(cands: list[Candidate], target_mode: str, mapping, legs, amp_coupling) -> tuple[Candidate, int]:
    """Pick the most likely candidate among those failing the fewest checks.
    Returns (choice, number of checks it fails)."""
    scored = []
    for rank, c in enumerate(cands):
        e = tokens_to_expr(c.tokens, target_mode, mapping)
        fails = 6 if e is None else physics_checks(e, legs, amp_coupling).n_failed
        scored.append((fails, rank, c))
    scored.sort(key=lambda x: (x[0], x[1]))
    return scored[0][2], scored[0][0]
