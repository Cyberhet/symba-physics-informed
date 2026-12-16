"""Common Task 1.2: dataset statistics, tokenization comparison, leakage audit.

    python scripts/eda.py            # writes results/eda.json and results/figures/*.png
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from symba import expr as E  # noqa: E402
from symba.data import load_dir  # noqa: E402
from symba.expr import canonical_from_text  # noqa: E402
from symba.indices import max_index_number, normalize_indices  # noqa: E402
from symba.physics import coupling_order, n_external_gluons, physics_checks  # noqa: E402
from symba.prepare import PrepConfig, group_key, leakage, make_example, random_split  # noqa: E402

FIG = ROOT / "results" / "figures"

TOKENIZATIONS = {
    "raw indices": PrepConfig("none", False, "raw"),
    "renumbered indices": PrepConfig("renumber", False, "raw"),
    "index classes": PrepConfig("class", False, "raw"),
    "index classes + flavor": PrepConfig("class", True, "raw"),
    "index classes + flavor, canonical prefix target": PrepConfig("class", True, "prefix"),
}


def stats(seqs):
    lens = [len(s) for s in seqs]
    return {"vocab": len({t for s in seqs for t in s}), "max_len": max(lens), "mean_len": round(float(np.mean(lens)), 1),
            "p95_len": int(np.percentile(lens, 95))}


def main():
    out: dict = {}
    FIG.mkdir(parents=True, exist_ok=True)
    for theory in ("QED", "QCD"):
        recs = load_dir(ROOT / "data" / "raw", theory)
        t: dict = {"rows": len(recs), "rows_per_file": dict(Counter(r.source_file for r in recs))}
        t["max_raw_index_number"] = max(max_index_number(r.amplitude) for r in recs)
        t["max_index_number_after_renumber"] = max(max_index_number(normalize_indices(r.amplitude, "renumber")) for r in recs)

        tok = {}
        for name, cfg in TOKENIZATIONS.items():
            exs = [make_example(r, cfg) for r in recs]
            tok[name] = {"input": stats([e.src for e in exs]), "target": stats([e.tgt for e in exs])}
        t["tokenization"] = tok

        groups = [group_key(r) for r in recs]
        t["unique_targets_raw"] = len({r.squared for r in recs})
        t["unique_targets_canonical"] = len({str(canonical_from_text(r.squared)) for r in recs})
        t["problem_groups"] = len(set(groups))
        t["group_sizes"] = sorted(Counter(groups).values(), reverse=True)
        leaks = []
        for seed in range(200):
            tr, _, te = random_split(len(recs), seed)
            leaks.append(leakage({groups[i] for i in tr}, [groups[i] for i in te]))
        t["random_split_test_leakage_mean"] = float(np.mean(leaks))
        t["random_split_test_leakage_min"] = float(np.min(leaks))

        checks = [physics_checks(canonical_from_text(r.squared), r.legs, coupling_order(r.amplitude)) for r in recs]
        t["true_targets_pass_physics_checks"] = sum(c.passed for c in checks) / len(recs)
        t["rows_with_2plus_external_gluons"] = sum(n_external_gluons(r.legs) >= 2 for r in recs)
        out[theory] = t
        print(theory, json.dumps({k: v for k, v in t.items() if k != "tokenization"}, indent=1))

    (ROOT / "results" / "eda.json").write_text(json.dumps(out, indent=1))
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # tokenization: mean target length, raw vs canonical
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, theory in zip(axes, ("QED", "QCD")):
        tok = out[theory]["tokenization"]
        names = list(tok)
        src = [tok[n]["input"]["vocab"] for n in names]
        ax.barh(range(len(names)), src, color="#4C72B0")
        ax.set_yticks(range(len(names)), [n.replace(", canonical", ",\ncanonical") for n in names], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("input vocabulary size")
        ax.set_title(theory)
        for i, v in enumerate(src):
            ax.text(v, i, f" {v}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "input_vocab.png", dpi=150)
    plt.close(fig)

    # duplication funnel
    fig, ax = plt.subplots(figsize=(7, 3.4))
    labels = ["rows", "unique raw targets", "unique canonical targets", "distinct problems\n(up to flavor + label swap)"]
    w = 0.38
    for k, theory in enumerate(("QED", "QCD")):
        t = out[theory]
        vals = [t["rows"], t["unique_targets_raw"], t["unique_targets_canonical"], t["problem_groups"]]
        xs = np.arange(len(vals)) + (k - 0.5) * w
        ax.bar(xs, vals, w, label=theory, color=["#4C72B0", "#DD8452"][k])
        for x, v in zip(xs, vals):
            ax.text(x, v, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylabel("count")
    ax.set_title("How much of the dataset is really distinct")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "duplication.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
