"""Scores of the final runs, pooled over test rows.

    python scripts/final_report.py                 # print
    python scripts/final_report.py --out results/final/summary.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from symba.stats import mcnemar_exact, pair_rows  # noqa: E402

# Exact-match results in the public notebooks of the 2026 contributor
# (github.com/Ria-K912/SYMBA-GSoC-tasks): one run, the same test rows as seed 42 here.
REFERENCE = {"QED": "vanilla 36/36, physics 36/36", "QCD": "vanilla 21/24, physics 20/24"}
REGIMES = {"random42": "Random split, seed 42 (2026 contributor's rows)", "random": "Random split, all seeds",
           "flavor": "Held-out flavor", "groupfold": "Unseen problems (5 folds)",
           "structfold": "Unseen kinematics (5 folds, hardest)"}
NAMES = {"retrieval_physics": "Lookup, no training", "retrieval_charge": "Lookup + charge rule, no training",
         "retrieval_process": "Lookup + all physics inputs, no training",
         "A0_vanilla": "Vanilla transformer", "A4_full": "Physics model (A4)", "A5_charge": "Physics + charge rule (A5)",
         "A6_final": "Final physics model (A6)"}


def load(folder: Path):
    data = defaultdict(dict)  # (theory, regime, model) -> {split|seed|row: {metric: bool}}
    for p in sorted(folder.glob("*.json")):
        r = json.loads(p.read_text())
        c = r["config"]
        if c["name"] not in NAMES:
            continue
        rows = (r["test"].get("greedy") or r["test"]["retrieval"])["rows"]
        regime = c["split"].split(":")[0]
        for reg in [regime] + (["random42"] if regime == "random" and c["seed"] == 42 else []):
            for x in rows:
                data[c["theory"], reg, c["name"]][f"{c['split']}|{c['seed']}|{x['uid']}"] = x
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "results" / "final"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data, lines = load(Path(args.runs)), []
    for theory in ("QED", "QCD"):
        for reg, title in REGIMES.items():
            found = [m for m in NAMES if (theory, reg, m) in data]
            if not found:
                continue
            lines += ["", f"**{theory}: {title}**", "", "| Model | Correct | Exact tokens | Rows |", "| --- | --- | --- | --- |"]
            for m in found:
                rows = data[theory, reg, m].values()
                n = len(rows)
                ok, ex = sum(x["numeq"] for x in rows), sum(x["exact"] for x in rows)
                lines.append(f"| {NAMES[m]} | {100 * ok / n:.1f}% ({ok}/{n}) | {100 * ex / n:.1f}% | {n} |")
            if reg == "random42":
                lines += ["", f"2026 contributor, exact match: {REFERENCE[theory]}"]
            a, b = data.get((theory, reg, "A6_final")), data.get((theory, reg, "A0_vanilla"))
            if a and b:
                pairs = pair_rows({k: v["numeq"] for k, v in a.items()}, {k: v["numeq"] for k, v in b.items()})
                if pairs:
                    t = mcnemar_exact(pairs)
                    lines += ["", f"A6 vs vanilla on {len(pairs)} shared rows: only A6 right {t['only_a']}, "
                                  f"only vanilla right {t['only_b']}, McNemar p = {t['p']:.2g}"]
    text = "\n".join(lines).strip() or "No finished runs yet."
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
