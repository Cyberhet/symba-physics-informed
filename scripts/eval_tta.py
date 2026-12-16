"""Re-score saved checkpoints with symmetry-vote decoding (src/symba/tta.py).

    python scripts/eval_tta.py --ckpts results/big/checkpoints/*.pt --out results/big/tta

Rebuilds each run's exact test split from its saved config and seed, then
writes one JSON per checkpoint with the same row format as the training runs
(decoder name "symmetry_vote"), so make_report.py and the paired tests can
read it next to greedy / beam / beam+physics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from symba.data import load_dir  # noqa: E402
from symba.evaluate import summarize  # noqa: E402
from symba.expr import to_sympy  # noqa: E402
from symba.model import ModelConfig  # noqa: E402
from symba.physics import coupling_order, numerically_equal, physics_checks  # noqa: E402
from symba.prepare import PrepConfig  # noqa: E402
from symba.train import ExperimentConfig, TrainConfig, build_sets, load_checkpoint  # noqa: E402
from symba.tta import symmetry_vote  # noqa: E402


def config_from_dict(d: dict) -> ExperimentConfig:
    d = dict(d)
    d["prep"] = PrepConfig(**d["prep"])
    d["model"] = ModelConfig(**d["model"])
    d["train"] = TrainConfig(**d["train"])
    return ExperimentConfig(**d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "results" / "big" / "tta"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for ck in args.ckpts:
        target = out_dir / Path(ck).with_suffix(".json").name
        if target.exists():
            print(f"skip {target.name}")
            continue
        model, sv, tv, cfgd = load_checkpoint(ck, args.device)
        cfg = config_from_dict(cfgd)
        if cfg.theory not in cache:
            cache[cfg.theory] = load_dir(args.raw, theory=cfg.theory)
        records = cache[cfg.theory]
        by_uid = {r.uid: r for r in records}
        _, _, test, _ = build_sets(records, cfg)
        t0, rows = time.time(), []
        for ex in test:
            rec = by_uid[ex.uid]
            pred, groups = symmetry_vote(model, rec, cfg.prep, sv, tv, cfg.train.max_tgt_len, cfg.train.beam, cfg.grammar)
            truth = to_sympy(rec.squared)
            ok = pred is not None and numerically_equal(pred, truth, rec.legs)
            chk = physics_checks(pred, rec.legs, coupling_order(rec.amplitude)) if pred is not None else None
            rows.append({"uid": ex.uid, "exact": False, "numeq": bool(ok), "token_acc": float("nan"),
                         "valid": pred is not None, "physics_ok": bool(chk and chk.passed),
                         "n_groups": len(groups), "votes": len(groups[0].perms) if groups else 0,
                         "truth_in_groups": any(numerically_equal(g.expr, truth, rec.legs) for g in groups)})
        res = {"config": cfgd, "test": {"symmetry_vote": {"summary": summarize(rows), "seconds": time.time() - t0, "rows": rows}}}
        target.write_text(json.dumps(res, indent=1, default=str))
        s = res["test"]["symmetry_vote"]["summary"]
        print(f"{target.name}: symmetry_vote numeq {s['numeq']:.3f} (n={s['n']}) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
