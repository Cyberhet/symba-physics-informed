"""The experiment registry: every run in the README comes from here.

Ablation ladder (each row adds one physics idea to the one above):

    A0 vanilla          index renumbering only (what Task 1.2 requires), raw MARTY target
    A1 +canonical       SymPy canonical prefix target + grammar-constrained decoding
    A2 +index classes   indices renamed by type (LOR/SPI/COL/FLD), not by letter
    A3 +flavor          flavor abstraction
    A4 +relabel (full)  momentum-label permutation augmentation
    A5 +charge          charge factor divided out exactly (QED only, see charge.py)
    A6 final            A5 without relabel augmentation, plus the external particles (in -> out)
                        in front of the amplitude, plus rare formula types drawn more often.
                        On QCD the same without the charge factor.

Physics-verified decoding is evaluated on every run as a decoding option
(greedy vs beam vs beam+physics), so it needs no extra training.

Controls and baselines:

    retrieval           nearest neighbour, no learning
    control_shuffled    full model trained on shuffled (input, target) pairs
    *_random            the same model on the random 80/10/10 split the test asks for
"""

from __future__ import annotations

from dataclasses import replace

from .model import ModelConfig
from .prepare import PrepConfig
from .train import ExperimentConfig, TrainConfig

LADDER = {
    "A0_vanilla": dict(prep=PrepConfig("renumber", False, "raw"), augment=False, grammar=False),
    "A1_canonical": dict(prep=PrepConfig("renumber", False, "prefix"), augment=False, grammar=True),
    "A2_index_classes": dict(prep=PrepConfig("class", False, "prefix"), augment=False, grammar=True),
    "A3_flavor": dict(prep=PrepConfig("class", True, "prefix"), augment=False, grammar=True),
    "A4_full": dict(prep=PrepConfig("class", True, "prefix"), augment=True, grammar=True),
    "A5_charge": dict(prep=PrepConfig("class", True, "prefix", charge=True), augment=True, grammar=True),
    "A6_final": dict(prep=PrepConfig("class", True, "prefix", process=True, charge=True), augment=False, grammar=True,
                     balance=True),
}


def default_train(theory: str) -> TrainConfig:
    return TrainConfig(epochs=150 if theory == "QED" else 100, eval_every=10)


HELD_OUT_FLAVOR = {"QED": ("c", "s", "mu"), "QCD": ("c", "s", "b")}  # one per seed
N_FOLDS = 5


def _run(name, theory, split, seed, model, train, **kw) -> ExperimentConfig:
    return ExperimentConfig(name=name, theory=theory, split=split, seed=seed, model=model, train=train, **kw)


def grid(theory: str, seeds=(0, 1, 2), model: ModelConfig | None = None,
         train: TrainConfig | None = None) -> list[ExperimentConfig]:
    """Every neural run behind the README, cheapest-to-most-informative order.

    1. random split (the split the test asks for): vanilla, full model, shuffled-label control
    2. held-out flavor (one flavor per seed): vanilla, +flavor, full
    3. held-out problems, 5-fold cross-validation over problem groups: the ablation ladder
    """
    model = model or ModelConfig()
    train = train or default_train(theory)
    L = LADDER
    runs: list[ExperimentConfig] = []
    for seed in seeds:
        runs.append(_run("A0_vanilla", theory, "random", seed, model, train, **L["A0_vanilla"]))
        runs.append(_run("A4_full", theory, "random", seed, model, train, **L["A4_full"]))
        runs.append(_run("control_shuffled", theory, "random", seed, model, train, shuffle_labels=True, **L["A4_full"]))
    for seed in seeds:
        split = f"flavor:{HELD_OUT_FLAVOR[theory][seed % 3]}"
        for name in ("A0_vanilla", "A3_flavor", "A4_full"):
            runs.append(_run(name, theory, split, seed, model, train, **L[name]))
    for fold in range(N_FOLDS):
        for name in ("A0_vanilla", "A1_canonical", "A3_flavor", "A4_full"):
            runs.append(_run(name, theory, f"groupfold:{fold}/{N_FOLDS}", 0, model, train, **L[name]))
    return runs


def final_grid(theory: str, seeds=(42, 0, 1, 2), model: ModelConfig | None = None,
               train: TrainConfig | None = None) -> list[ExperimentConfig]:
    """The final comparison: vanilla vs physics models, same size and same budget.

    Seed 42 of the random split has the same test rows as random.seed(42) +
    random.shuffle over the rows in file order, 80/10/10.
    """
    model = model or ModelConfig()
    train = train or default_train(theory)
    ladder = LADDER | {"A6_final": LADDER["A6_final"] | {"prep": replace(LADDER["A6_final"]["prep"], charge=theory == "QED")}}
    best = ("A4_full", "A5_charge", "A6_final") if theory == "QED" else ("A4_full", "A6_final")
    runs = [_run(n, theory, "random", s, model, train, **ladder[n]) for s in seeds for n in ("A0_vanilla", *best)]
    for fold in range(N_FOLDS):
        runs += [_run(n, theory, f"groupfold:{fold}/{N_FOLDS}", 0, model, train, **ladder[n])
                 for n in ("A0_vanilla", *best)]
    if theory == "QED":
        for s in (0, 1, 2):
            runs += [_run(n, theory, f"flavor:{HELD_OUT_FLAVOR[theory][s]}", s, model, train, **ladder[n]) for n in best]
        for fold in range(N_FOLDS):
            runs += [_run(n, theory, f"structfold:{fold}/{N_FOLDS}", 0, model, train, **ladder[n]) for n in best]
    return runs


def run_filename(cfg: ExperimentConfig) -> str:
    split = cfg.split.replace(":", "-").replace("/", "of")
    return f"{cfg.name}__{cfg.theory}__{split}__seed{cfg.seed}.json"


def with_overrides(cfg: ExperimentConfig, **train_overrides) -> ExperimentConfig:
    return replace(cfg, train=replace(cfg.train, **train_overrides)) if train_overrides else cfg
