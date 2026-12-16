"""An interrupted run that is resumed must end exactly like an uninterrupted one."""
import pytest
import torch

from symba import train as T
from symba.model import ModelConfig
from symba.prepare import PrepConfig, make_example
from symba.tokenizer import Vocab


class Killed(Exception):
    pass


def setup(rows, **kw):
    ex = [make_example(r, PrepConfig()) for r in rows]
    for e, r in zip(ex, rows):
        e.variants = [make_example(r, PrepConfig(), p) for p in T.augment.IN_OUT_PERMS]
    allx = [v for e in ex for v in e.variants]
    sv, tv = Vocab.build([e.src for e in allx]), Vocab.build([e.tgt for e in allx])
    cfg = T.ExperimentConfig(name="t", theory="QED", grammar=False,
                             model=ModelConfig(d_model=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32),
                             train=T.TrainConfig(epochs=20, batch_size=2, eval_every=10, max_tgt_len=8, **kw))
    return ex, sv, tv, cfg


def run(args, path, log=lambda m: None):
    ex, sv, tv, cfg = args
    T.set_seed(0)
    return T.train_model(ex, ex, sv, tv, cfg, log, "cpu", path)


def kill_at(text):
    def log(m):
        if text in m:
            raise Killed
    return log


def test_resume_equals_uninterrupted(rows, tmp_path):
    args = setup(rows)
    full, h_full = run(args, None)
    path = tmp_path / "p.pt"
    with pytest.raises(Killed):  # dies in epoch 10, after the save at epoch 5
        run(args, path, kill_at("epoch   10"))
    logs = []
    again, h_again = run(args, path, logs.append)
    assert any("RESUMED: 5 of 20" in m for m in logs)
    assert h_again == h_full
    for a, b in zip(full.state_dict().values(), again.state_dict().values()):
        assert torch.equal(a, b)


def test_damaged_or_foreign_progress_is_ignored(rows, tmp_path):
    path = tmp_path / "p.pt"
    path.write_bytes(b"not a checkpoint")
    logs = []
    run(setup(rows), path, logs.append)
    assert any("from epoch 0" in m for m in logs)
    logs = []
    run(setup(rows, lr=1e-3), path, logs.append)  # same file, other settings
    assert any("different settings" in m for m in logs)
