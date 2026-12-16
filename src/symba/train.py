"""Training and evaluation of one experiment.

An experiment = (theory, split, seed, data representation, augmentation,
control flag). Everything random is seeded, the test split is only decoded
once at the end, and model selection uses the validation split only.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import augment
from .data import Record
from .decode import PrefixGrammar, beam_search, greedy, physics_rerank, tokens_to_expr
from .evaluate import summarize
from .expr import to_sympy
from .model import ModelConfig, Seq2SeqTransformer
from .physics import numerically_equal, physics_checks
from .prepare import Example, PrepConfig, group_key, grouped_split, leakage, make_example, random_split
from .tokenizer import Vocab


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 8
    lr: float = 2e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    label_smoothing: float = 0.0
    grad_clip: float = 1.0
    eval_every: int = 10
    patience: int = 5               # evals without val improvement before stopping
    max_tgt_len: int = 400
    beam: int = 5


@dataclass
class ExperimentConfig:
    name: str
    theory: str
    split: str = "grouped"          # random | grouped
    seed: int = 0
    prep: PrepConfig = field(default_factory=PrepConfig)
    augment: bool = True
    grammar: bool = True
    shuffle_labels: bool = False    # control experiment
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------ data ----

def split_records(records: list[Record], split: str, seed: int):
    """Three evaluation regimes, from easiest to hardest:

    random          the 80/10/10 row split the test asks for (near-copies leak)
    flavor:<f>      every row with flavor <f> on a leg is held out: tests
                    whether the model handles a flavor it never saw
    groupfold:i/K   fold i of K over problem groups: every test row is a
                    problem (up to flavor and label swaps) never seen in training
    """
    groups = [group_key(r) for r in records]
    if split == "random":
        tr, va, te = random_split(len(records), seed)
    elif split == "grouped":
        tr, va, te = grouped_split(groups, seed)
    elif split.startswith("flavor:"):
        f = split.split(":", 1)[1]
        te = [i for i, r in enumerate(records) if f in r.legs]
        rest = [i for i, r in enumerate(records) if f not in r.legs]
        rng = random.Random(seed)
        rng.shuffle(rest)
        n_val = max(1, round(0.1 * len(records)))
        va, tr = sorted(rest[:n_val]), sorted(rest[n_val:])
    elif split.startswith("groupfold:"):
        i, k = (int(x) for x in split.split(":", 1)[1].split("/"))
        keys = sorted(set(groups))
        random.Random(1234).shuffle(keys)  # fixed fold assignment for every seed and model
        folds = [keys[j::k] for j in range(k)]
        test_keys = set(folds[i])
        rest_keys = [g for g in keys if g not in test_keys]
        rng = random.Random(seed)
        rng.shuffle(rest_keys)
        n_val = max(1, round(0.12 * len(keys)))
        val_keys = set(rest_keys[:n_val])
        te = [j for j, g in enumerate(groups) if g in test_keys]
        va = [j for j, g in enumerate(groups) if g in val_keys]
        tr = [j for j, g in enumerate(groups) if g not in test_keys and g not in val_keys]
    else:
        raise ValueError(split)
    return (tr, va, te), groups


def build_sets(records, cfg: ExperimentConfig):
    (tr, va, te), groups = split_records(records, cfg.split, cfg.seed)
    # One example per training row; with augmentation each row also carries its
    # relabeled copies and a random one is drawn every epoch, so augmented and
    # plain runs take the same number of gradient steps (a fair comparison).
    train = [make_example(records[i], cfg.prep, group=groups[i]) for i in tr]
    if cfg.augment:
        for ex, i in zip(train, tr):
            ex.variants = [make_example(records[i], cfg.prep, p, groups[i]) for p in augment.IN_OUT_PERMS]
    val = [make_example(records[i], cfg.prep, group=groups[i]) for i in va]
    test = [make_example(records[i], cfg.prep, group=groups[i]) for i in te]
    if cfg.shuffle_labels:  # break the input -> target link, keep everything else
        rng = random.Random(cfg.seed + 999)
        order = list(range(len(train)))
        rng.shuffle(order)
        # snapshot first: every row takes the targets of a random partner row
        snap = [(train[j].tgt, {v.perm: v.tgt for v in train[j].variants}) for j in order]
        for ex, (t, by_perm) in zip(train, snap):
            ex.tgt = t
            for v in ex.variants:
                v.tgt = by_perm[v.perm]
    train_groups = {groups[i] for i in tr}
    info = {
        "n_train_rows": len(tr), "n_val": len(va), "n_test": len(te),
        "n_train_examples": len(train),
        "test_leakage": leakage(train_groups, [groups[i] for i in te]),
        "val_leakage": leakage(train_groups, [groups[i] for i in va]),
    }
    return train, val, test, info


def draw_variants(examples: list[Example], rng: random.Random) -> list[Example]:
    return [rng.choice(ex.variants) if ex.variants else ex for ex in examples]


def batches(examples: list[Example], sv: Vocab, tv: Vocab, bs: int, shuffle: bool, rng: random.Random):
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].src))
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    if shuffle:
        rng.shuffle(chunks)
    for ch in chunks:
        src = [sv.encode(examples[i].src) for i in ch]
        tgt = [tv.encode(examples[i].tgt) for i in ch]
        S = max(map(len, src))
        T = max(map(len, tgt))
        src_t = torch.tensor([s + [sv.pad] * (S - len(s)) for s in src])
        tgt_t = torch.tensor([t + [tv.pad] * (T - len(t)) for t in tgt])
        yield ch, src_t, tgt_t


# -------------------------------------------------------------- training ----

def train_model(train, val, sv, tv, cfg: ExperimentConfig, log=print, device: str = "cpu"):
    tc = cfg.train
    model = Seq2SeqTransformer(len(sv), len(tv), sv.pad, tv.pad, cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    steps_per_epoch = math.ceil(len(train) / tc.batch_size)
    total = steps_per_epoch * tc.epochs
    warm = max(1, int(tc.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    loss_fn = nn.CrossEntropyLoss(ignore_index=tv.pad, label_smoothing=tc.label_smoothing)
    grammar = PrefixGrammar(tv) if (cfg.grammar and cfg.prep.target == "prefix") else None
    rng = random.Random(cfg.seed)
    best = (-1.0, float("inf"))
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, tc.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for _, src, tgt in batches(draw_variants(train, rng), sv, tv, tc.batch_size, True, rng):
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, tgt[:, :-1])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            sched.step()
            tot += loss.item() * src.size(0)
            n += src.size(0)
        if epoch % tc.eval_every == 0 or epoch == tc.epochs:
            val_loss = eval_loss(model, val, sv, tv, loss_fn, device)
            preds = predict_greedy(model, val, sv, tv, tc.max_tgt_len, grammar)
            val_acc = float(np.mean([p == ex.tgt for p, ex in zip(preds, val)])) if val else 0.0
            history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_loss": val_loss, "val_seq_acc": val_acc})
            log(f"  epoch {epoch:4d}  train {tot / max(n, 1):.4f}  val {val_loss:.4f}  val_acc {val_acc:.3f}")
            if (val_acc, -val_loss) > (best[0], -best[1]):
                best = (val_acc, val_loss)
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= tc.patience:
                    log(f"  early stop at epoch {epoch}")
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def eval_loss(model, data, sv, tv, loss_fn, device="cpu") -> float:
    model.eval()
    tot, n = 0.0, 0
    for _, src, tgt in batches(data, sv, tv, 32, False, random.Random(0)):
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt[:, :-1])
        tot += loss_fn(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).item() * src.size(0)
        n += src.size(0)
    return tot / max(n, 1)


def predict_greedy(model, data, sv, tv, max_len, grammar):
    out: list[list[str] | None] = [None] * len(data)
    device = next(model.parameters()).device
    for idx, src, _ in batches(data, sv, tv, 16, False, random.Random(0)):
        for i, p in zip(idx, greedy(model, src.to(device), tv, max_len, grammar)):
            out[i] = p
    return out


# ------------------------------------------------------------ evaluation ----

def score_prediction(tokens, ex: Example, target_mode: str) -> dict:
    exact = tokens == ex.tgt
    pred_expr = tokens_to_expr(tokens, target_mode, ex.mapping)
    truth = to_sympy(ex.truth_text)
    num_eq = bool(exact) or (pred_expr is not None and numerically_equal(pred_expr, truth, ex.legs))
    checks = physics_checks(pred_expr, ex.legs, ex.amp_coupling) if pred_expr is not None else None
    tok_acc = sum(a == b for a, b in zip(tokens, ex.tgt)) / max(len(ex.tgt), 1)
    return {
        "uid": ex.uid, "exact": bool(exact), "numeq": num_eq, "token_acc": tok_acc,
        "valid": pred_expr is not None, "physics_ok": bool(checks and checks.passed),
        "len_pred": len(tokens), "len_true": len(ex.tgt),
    }


def evaluate_split(model, data, sv, tv, cfg: ExperimentConfig, decoders=("greedy", "beam", "beam+physics")):
    tc = cfg.train
    grammar = PrefixGrammar(tv) if (cfg.grammar and cfg.prep.target == "prefix") else None
    results = {}
    if "greedy" in decoders:
        t0 = time.time()
        preds = predict_greedy(model, data, sv, tv, tc.max_tgt_len, grammar)
        rows = [score_prediction(p, ex, cfg.prep.target) for p, ex in zip(preds, data)]
        results["greedy"] = {"rows": rows, "seconds": time.time() - t0}
    if "beam" in decoders or "beam+physics" in decoders:
        t0 = time.time()
        rows_b, rows_p = [], []
        for ex in data:
            src = torch.tensor([sv.encode(ex.src)], device=next(model.parameters()).device)
            cands = beam_search(model, src, tv, tc.max_tgt_len, tc.beam, grammar)
            rows_b.append(score_prediction(cands[0].tokens, ex, cfg.prep.target))
            choice, _ = physics_rerank(cands, cfg.prep.target, ex.mapping, ex.legs, ex.amp_coupling)
            r = score_prediction(choice.tokens, ex, cfg.prep.target)
            r["truth_in_beam"] = any(c.tokens == ex.tgt for c in cands)
            rows_p.append(r)
        dt = time.time() - t0
        results["beam"] = {"rows": rows_b, "seconds": dt}
        results["beam+physics"] = {"rows": rows_p, "seconds": dt}
    return {k: {"summary": summarize(v["rows"]), "seconds": v["seconds"], "rows": v["rows"]} for k, v in results.items()}


def run_experiment(records: list[Record], cfg: ExperimentConfig, out_dir: str | Path, log=print,
                   device: str = "cpu", save_model: bool = False) -> dict:
    set_seed(cfg.seed)
    t0 = time.time()
    train, val, test, info = build_sets(records, cfg)
    all_train = [v for ex in train for v in (ex.variants or [ex])]
    sv = Vocab.build([ex.src for ex in all_train])
    tv = Vocab.build([ex.tgt for ex in all_train])
    log(f"[{cfg.name}] {cfg.theory} split={cfg.split} seed={cfg.seed} train={len(train)} val={len(val)} "
        f"test={len(test)} leak={info['test_leakage']:.2f} src_vocab={len(sv)} tgt_vocab={len(tv)}")
    # decoding budget: a little above the longest training target
    cfg = replace(cfg, train=replace(cfg.train, max_tgt_len=int(1.3 * max(len(e.tgt) for e in all_train)) + 5))
    model, history = train_model(train, val, sv, tv, cfg, log, device)
    test_res = evaluate_split(model, test, sv, tv, cfg)
    result = {
        "config": json.loads(json.dumps(asdict(cfg), default=str)),
        "info": info | {"n_params": model.n_params(), "src_vocab": len(sv), "tgt_vocab": len(tv),
                        "max_src_len": max(len(e.src) for e in all_train), "max_tgt_len": max(len(e.tgt) for e in all_train),
                        "train_seconds": time.time() - t0},
        "history": history,
        "test": test_res,
    }
    from .experiments import run_filename
    out = Path(out_dir) / run_filename(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    if save_model:
        save_checkpoint(model, sv, tv, cfg, out.parent / "checkpoints" / out.with_suffix(".pt").name)
    s = test_res["beam+physics"]["summary"]
    log(f"[{cfg.name}] test exact {s['exact']:.3f}  numeq {s['numeq']:.3f}  physics_ok {s['physics_ok']:.3f}  "
        f"({time.time() - t0:.0f}s)")
    return result


# ------------------------------------------------------------ checkpoints ----

def save_checkpoint(model, sv: Vocab, tv: Vocab, cfg: ExperimentConfig, path: str | Path) -> None:
    """Everything predict.py needs: weights, both vocabularies and the config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "src_vocab": sv.itos, "tgt_vocab": tv.itos,
                "config": json.loads(json.dumps(asdict(cfg), default=str))}, path)


def load_checkpoint(path: str | Path, device: str = "cpu"):
    """Returns (model, src_vocab, tgt_vocab, config_dict)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    sv, tv = Vocab(ck["src_vocab"]), Vocab(ck["tgt_vocab"])
    model = Seq2SeqTransformer(len(sv), len(tv), sv.pad, tv.pad, ModelConfig(**ck["config"]["model"])).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, sv, tv, ck["config"]
