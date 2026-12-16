"""Run the retrieval baseline and every neural run of the grid.

    python scripts/run_experiments.py --theory QED                 # everything for QED
    python scripts/run_experiments.py --theory QCD --worker 0/2    # half of the QCD runs (run 1/2 in parallel)
    python scripts/run_experiments.py --theory QED --only A4_full --epochs 20 --seeds 0   # quick check

Results go to results/runs/*.json (one file per run); scripts/make_report.py
turns them into the README tables and charts. Finished runs are skipped, so an
interrupted job can simply be restarted.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from symba.baselines import NearestNeighbour  # noqa: E402
from symba.data import load_dir  # noqa: E402
from symba.evaluate import summarize  # noqa: E402
from symba.experiments import final_grid, grid, run_filename, with_overrides  # noqa: E402
from symba.prepare import PrepConfig  # noqa: E402
from symba.train import ExperimentConfig, build_sets, run_experiment, score_prediction  # noqa: E402


def run_retrieval(records, splits: list[tuple[str, int]], theory: str, out_dir: Path):
    for split, seed in splits:
        for name, prep in (("retrieval_raw", PrepConfig("renumber", False, "raw")),
                           ("retrieval_physics", PrepConfig("class", True, "prefix")),
                           ("retrieval_charge", PrepConfig("class", True, "prefix", charge=True)),
                           ("retrieval_process", PrepConfig("class", True, "prefix", process=True, charge=theory == "QED"))):
            if prep.charge and theory != "QED":
                continue
            cfg = ExperimentConfig(name=name, theory=theory, split=split, seed=seed, prep=prep, augment=False)
            out = out_dir / run_filename(cfg)
            if out.exists():
                continue
            train, _, test, info = build_sets(records, cfg)
            model = NearestNeighbour(train)
            rows = [score_prediction(model.predict(ex), ex, prep.target) for ex in test]
            res = {"config": {"name": name, "theory": theory, "split": split, "seed": seed},
                   "info": info, "test": {"retrieval": {"summary": summarize(rows), "rows": rows}}}
            out.write_text(json.dumps(res, indent=1))
            print(f"[{name}] {theory} {split} seed={seed} exact={res['test']['retrieval']['summary']['exact']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--theory", choices=["QED", "QCD"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--final", action="store_true", help="the final comparison grid (seed 42, charge factor, hardest split)")
    ap.add_argument("--batch", type=int, default=None, help="override batch size")
    ap.add_argument("--eval-every", type=int, default=None, help="epochs between validation passes")
    ap.add_argument("--only", nargs="*", default=None, help="run names to keep, e.g. A4_full")
    ap.add_argument("--splits", nargs="*", default=None, help="split prefixes to keep: random flavor groupfold")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--worker", default="0/1", help="i/N: run every N-th job starting at i")
    ap.add_argument("--device", default="cpu", help="cpu | mps | cuda")
    ap.add_argument("--patience", type=int, default=None, help="override early-stopping patience (in evaluations)")
    ap.add_argument("--save-models", action="store_true", help="also save weights + vocabularies to <out>/checkpoints/")
    ap.add_argument("--lr", type=float, default=None, help="override learning rate")
    ap.add_argument("--model", default=None, help="override model size as d_model,n_heads,n_enc,n_dec,d_ff")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    wi, wn = (int(x) for x in args.worker.split("/"))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_dir(args.raw, theory=args.theory)
    if args.final:
        runs = final_grid(args.theory, seeds=tuple(args.seeds or (42, 0, 1, 2)))
    else:
        runs = grid(args.theory, seeds=tuple(args.seeds or (0, 1, 2)))
    if args.only:
        runs = [r for r in runs if r.name in args.only]
    if args.splits:
        runs = [r for r in runs if any(r.split.startswith(p) for p in args.splits)]
    print(f"{len(records)} {args.theory} records, {len(runs)} neural runs in the grid", flush=True)

    if wi == 0:
        run_retrieval(records, sorted({(r.split, r.seed) for r in runs}), args.theory, out_dir)

    for k, cfg in enumerate(runs):
        if k % wn != wi:
            continue
        if args.epochs:
            cfg = with_overrides(cfg, epochs=args.epochs)
        if args.patience:
            cfg = with_overrides(cfg, patience=args.patience)
        if args.batch:
            cfg = with_overrides(cfg, batch_size=args.batch)
        if args.eval_every:
            cfg = with_overrides(cfg, eval_every=args.eval_every)
        if args.lr:
            cfg = with_overrides(cfg, lr=args.lr)
        if args.model:
            d, h, ne, nd, ff = (int(x) for x in args.model.split(","))
            cfg = replace(cfg, model=replace(cfg.model, d_model=d, n_heads=h, n_enc=ne, n_dec=nd, d_ff=ff))
        out = out_dir / run_filename(cfg)
        if out.exists():
            print(f"skip {out.name}", flush=True)
            continue
        t0 = time.time()
        run_experiment(records, cfg, out_dir, device=args.device, save_model=args.save_models)
        print(f"done {out.name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
