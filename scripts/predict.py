"""Predict |M|^2 for one amplitude with a saved checkpoint.

    python scripts/predict.py --ckpt checkpoints/A4_full__QED.pt --line "<one line of a SYMBA data file>"
    python scripts/predict.py --ckpt checkpoints/A4_full__QED.pt --file data/raw/QED-2-to-2-diag-TreeLevel-0.txt --row 3

A data line is "interaction : diagram : amplitude : squared". The squared
amplitude may be left out; if it is there, the prediction is also checked
against it numerically. The script prints the prediction in real particle
names, whether it passes the truth-free physics checks and, with a truth, whether
it is correct.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import sympy as sp  # noqa: E402
import torch  # noqa: E402

from symba import charge, flavor  # noqa: E402
from symba.data import FIELD_SEP, parse_legs  # noqa: E402
from symba.decode import PrefixGrammar, beam_search, physics_rerank, tokens_to_expr  # noqa: E402
from symba.expr import to_sympy  # noqa: E402
from symba.indices import normalize_indices  # noqa: E402
from symba.physics import coupling_order, numerically_equal, physics_checks  # noqa: E402
from symba.prepare import process_tokens  # noqa: E402
from symba.tokenizer import tokenize_amplitude  # noqa: E402
from symba.train import load_checkpoint  # noqa: E402


def encode_amplitude(interaction: str, amplitude: str, prep: dict):
    legs = parse_legs(interaction)
    amp = normalize_indices(amplitude, prep["index_mode"])
    mapping = flavor.build_mapping(legs, amp) if prep["flavor_abstraction"] else {}
    if mapping:
        amp = flavor.abstract(amp, mapping)
    c2 = sp.Integer(1)
    if prep.get("charge"):
        c2, amp = charge.split_prefactor(amp)
    src = tokenize_amplitude(amp)
    if prep.get("process"):
        src = process_tokens(legs, mapping) + src
    return src, legs, mapping, c2


def predict(ckpt: str, interaction: str, amplitude: str, beam: int = 5, max_len: int = 400, device: str = "cpu"):
    model, sv, tv, cfg = load_checkpoint(ckpt, device)
    prep = cfg["prep"]
    if prep["target"] != "prefix":
        raise SystemExit("predict.py supports prefix-target checkpoints only")
    src_tokens, legs, mapping, c2 = encode_amplitude(interaction, amplitude, prep)
    unknown = [t for t in src_tokens if t not in sv.stoi]
    src = torch.tensor([sv.encode(src_tokens)], device=device)
    grammar = PrefixGrammar(tv) if cfg["grammar"] else None
    with torch.no_grad():
        cands = beam_search(model, src, tv, max_len, beam, grammar)
    amp_coupling = coupling_order(amplitude)
    choice, n_failed = physics_rerank(cands, "prefix", mapping, legs, amp_coupling)
    expr = tokens_to_expr(choice.tokens, "prefix", mapping)
    if expr is not None:
        expr = c2 * expr
    return {"expr": expr, "legs": legs, "physics_failed": n_failed, "unknown_tokens": unknown,
            "checks": physics_checks(expr, legs, amp_coupling) if expr is not None else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--line", help="one data line: interaction : diagram : amplitude [: squared]")
    g.add_argument("--file", help="a SYMBA data file (use with --row)")
    ap.add_argument("--row", type=int, default=0, help="0-based row in --file")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    line = args.line if args.line else Path(args.file).read_text().splitlines()[args.row]
    parts = [p.strip() for p in line.split(FIELD_SEP)]
    if len(parts) not in (3, 4):
        raise SystemExit("expected 'interaction : diagram : amplitude [: squared]'")
    interaction, amplitude = parts[0], parts[2]
    truth = parts[3] if len(parts) == 4 else None

    out = predict(args.ckpt, interaction, amplitude, beam=args.beam, device=args.device)
    print("legs:          ", " ".join(out["legs"]))
    if out["unknown_tokens"]:
        print("warning: tokens never seen in training:", sorted(set(out["unknown_tokens"])))
    print("prediction:    ", out["expr"])
    c = out["checks"]
    print("physics checks:", "pass" if c is not None and c.passed else f"fail ({out['physics_failed']} failed)")
    if truth is not None:
        ok = out["expr"] is not None and numerically_equal(out["expr"], to_sympy(truth), out["legs"])
        print("matches truth: ", ok)


if __name__ == "__main__":
    main()
