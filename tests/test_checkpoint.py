import torch

from symba.model import ModelConfig, Seq2SeqTransformer
from symba.tokenizer import Vocab
from symba.train import ExperimentConfig, load_checkpoint, save_checkpoint


def test_checkpoint_round_trip(tmp_path):
    sv, tv = Vocab(["a", "b", "c"]), Vocab(["x", "y"])
    cfg = ExperimentConfig(name="t", theory="QED", model=ModelConfig(d_model=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32))
    torch.manual_seed(0)
    model = Seq2SeqTransformer(len(sv), len(tv), sv.pad, tv.pad, cfg.model).eval()
    path = tmp_path / "m.pt"
    save_checkpoint(model, sv, tv, cfg, path)
    loaded, sv2, tv2, cfg2 = load_checkpoint(path)
    assert sv2.itos == sv.itos and tv2.itos == tv.itos and cfg2["model"]["d_model"] == 16
    src = torch.tensor([sv.encode(["a", "c"])])
    tgt = torch.tensor([[tv.bos, tv.stoi["x"]]])
    with torch.no_grad():
        assert torch.allclose(model(src, tgt), loaded(src, tgt))
