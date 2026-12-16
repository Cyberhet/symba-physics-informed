# Physics-informed encoding and decoding for squared amplitudes

ML4SCI SYMBA evaluation test: **Common Task 1.2** (data preprocessing and tokenization) and **Specific Test 2.1/2.2** (physics-informed model), trained and evaluated separately on QED 2→2 and QCD 2→2.

**Summary.**

1. **The dataset is far smaller than it looks.** The 360 QED and 234 QCD rows contain only **27 and 10 distinct problems**. Most rows are the same squared amplitude with a different fermion flavor, or with p₁↔p₂ / p₃↔p₄ swapped. Under the random 80/10/10 split the test asks for, **~100% of test rows have their problem in the training set**, and a nearest-neighbour lookup scores 67% (QED) and 96% (QCD). On that split, accuracy mostly measures recall.
2. I evaluate in three regimes of increasing difficulty: the required random split, **held-out flavor** (a quark or lepton never seen in training) and **held-out problems** (5-fold cross-validation over problem groups).
3. Four physics ideas, each switchable for ablation: canonical SymPy prefix targets with grammar-constrained decoding, type-aware index normalization, **flavor abstraction** (an exact symmetry used as an encoding) and **momentum-relabeling augmentation**.
4. **Physics-verified decoding:** beam candidates are checked without the true answer (real, non-negative, dimensionless, right coupling order) and reranked. On all 594 true targets the checks pass 100%, after one physics-motivated exception described below.
5. **Main findings.** Flavor abstraction takes the transformer from **0% to 73%** on an unseen QED flavor. QCD needs 4× the training budget: at 400 epochs the full model goes from 15% to 85% on the random split, and the flavor model from 4% to 92% (96% with physics reranking) on an unseen quark. The few unseen problems the model solves are known kinematic structures with a new charge factor; no method derives a new structure.

## Results

The headline metric is **numerical equivalence**: the predicted |M|² is evaluated at 12 random physical phase-space points and must match the truth to a relative 1e-6, so a correct answer written differently still counts. The main tables use greedy decoding with the grammar mask, the same decoder for every model. Numbers are the mean ± std over seeds, with the 95% Wilson interval pooled over test rows in brackets. The full generated tables are in [`results/tables.md`](results/tables.md).

| QED 2→2 | Random split (as in the test) | Held-out flavor | Held-out problems |
| --- | --- | --- | --- |
| Nearest-neighbour retrieval | 29.6 ± 5.8 [22, 39] | 0.0 [0, 2] | 0.0 [0, 1] |
| **Retrieval + physics encoding** | **66.7 ± 10.0** [57, 75] | 65.1 ± 11.5 [58, 71] | 0.0 [0, 1] |
| Control: shuffled labels | 9.3 ± 4.2 [5, 16] | – | – |
| A0 vanilla transformer | 46.3 ± 10.5 [37, 56] | 0.0 [0, 2] | 11.4 [9, 15] |
| A3 + index classes + flavor abstraction | – | **72.9 ± 5.0** [66, 79] | 0.0 [0, 1] |
| A4 full (+ relabel augmentation) | 51.9 ± 16.7 [43, 61] | 70.8 ± 9.0 [64, 77] | 8.3 [6, 12] |

| QCD 2→2 (100 epochs) | Random split (as in the test) | Held-out flavor | Held-out problems |
| --- | --- | --- | --- |
| Nearest-neighbour retrieval | 29.2 ± 11.0 [20, 41] | 0.0 [0, 2] | 0.0 [0, 2] |
| **Retrieval + physics encoding** | **95.8** [88, 99] | **94.4 ± 4.9** [90, 97] | 0.0 [0, 2] |
| Control: shuffled labels | 0.0 [0, 5] | – | – |
| A0 vanilla transformer | 0.0 [0, 5] | 0.0 [0, 2] | 0.0 [0, 2] |
| A3 + index classes + flavor abstraction | – | 3.7 ± 6.4 [2, 8] | 0.0 [0, 2] |
| A4 full | 15.3 ± 16.8 [9, 25] | 0.0 [0, 2] | 0.0 [0, 2] |

### QCD 2→2: longer training (extra experiment)

Same models, data, splits and seeds as above, trained 400 epochs instead of 100 with early stopping off. Numerical-equivalence % (greedy / beam + physics rerank), pooled over seeds.

| Model | Regime | 100 epochs | 400 epochs |
| --- | --- | --- | --- |
| A3 + index classes + flavor | Held-out flavor | 3.7 / 0.0 (n=162) | 92.0 / 96.3 (n=162) |
| A4 + relabel augmentation (full) | Random 80/10/10 split (as in the test) | 15.3 / 6.9 (n=72) | 84.7 / 83.3 (n=72) |
| A4 + relabel augmentation (full) | Held-out flavor | 0.0 / 0.0 (n=162) | 86.4 / 86.4 (n=162) |
| A4 + relabel augmentation (full) | Held-out problems (5-fold CV) | 0.0 / 0.0 (n=234) | 0.0 / 0.0 (n=234) |

For reference, the physics-encoded lookup scores 95.8% on the random split and 94.4% on held-out flavor, and 0% on held-out problems. Logs: `results/logs/qcd_long*.log`, run files: `results/qcd_long/`.

![QED accuracy](results/figures/accuracy_QED.png)
![QCD accuracy](results/figures/accuracy_QCD.png)

### What the numbers say

1. **The random split measures recall.** Every test row's problem is already in training. A nearest-neighbour lookup with the physics encoding scores 67% on QED and 96% on QCD, and on that split it is the strongest method. A score on the split the test asks for should be read next to this lookup baseline, not next to 0.
2. **The physics encoding is what transfers to a new flavor.** When every row with a given quark or lepton is held out, the vanilla transformer and raw retrieval both score **0%**: they have never seen that token. With flavor abstraction the same network gets **73% on QED** and beats the physics-encoded lookup (65%). The abstraction is an exact symmetry, so this gain costs nothing in correctness.
3. **Unseen problems are mostly out of reach, and the successes have a precise shape.** On held-out problem groups the transformers get 0–11% on QED and 0% on QCD. All lookups get 0% there. I checked what the QED successes are. In fold 2, every correct row is d s → d s scattering, whose answer carries the factor 8/81. Training contains the same expression with factors 8, 8/9, 32/9 and 128/81, which belong to other charge combinations. So the model learned to put a new charge product Q₁²Q₂² onto a kinematic structure it had seen. No model produced a correct answer for a genuinely new kinematic structure.
4. **QCD was undertrained at 100 epochs.** With inputs up to 1,646 tokens and 157–210 training rows, the QCD runs end with the training loss still falling. Trained for 400 epochs with early stopping off (table above), the full model goes from 15% to 85% on the random split and from 0% to 86% on held-out flavor, and the flavor model reaches 92% greedy and 96% with beam plus physics rerank, level with the lookup (94%). Held-out problems stay at 0% even at 400 epochs, so more training fixes recall and flavor transfer but not new kinematic structures. This is an extra, clearly separated experiment. The 100-epoch grid is kept as run, so every row within it compares like with like.
5. **The fixed beam and physics reranking help a little, on QED only.** On QED, beam plus physics rerank lifts the full model from 51.9% to 57.4% (random) and from 70.8% to 73.4% (held-out flavor), and nearly every output passes the physics checks. On QCD at 100 epochs, beam is behind greedy: the correct answer is often among the 5 candidates (32% of rows) but not ranked first. At 400 epochs the two are level. Detailed decoder tables are in `results/tables.md`.
6. **The shuffled-label control** reaches 9% on QED, from the most common answers alone. Every claim above clears that floor.

**A bug I found and fixed.** The first version of beam search stopped as soon as `beam` hypotheses had finished. Short outputs finish first and have the larger total log-probability, so long correct answers were never reached, and beam scored below greedy. The fix keeps searching until no live hypothesis can beat the worst finished one on length-normalised score. `tests/test_decode.py::test_beam_does_not_stop_at_first_short_finishes` fails on the old code and passes on the new one. Every number above for the full model comes from re-runs with the fixed decoder. The other models are reported with greedy decoding, which the bug never touched.

Token accuracy is logged for every run but not used to compare models: raw-string and prefix targets have different lengths and vocabularies, so their token accuracies do not measure the same thing.

## Contents

```
src/symba/
  data.py           raw files -> records (interaction, diagram, amplitude, squared amplitude, external legs)
  indices.py        dummy-index normalization (none | renumber | by index type)
  flavor.py         flavor abstraction and its exact inverse
  expr.py           SymPy parsing, canonical form, prefix serialization and parsing
  tokenizer.py      amplitude lexer, vocabularies
  augment.py        momentum-label permutations (exact augmentation)
  prepare.py        examples, problem-group keys, splits, leakage
  physics.py        phase-space sampler, numerical equivalence, truth-free physics checks
  model.py          encoder-decoder Transformer (same for every variant)
  decode.py         greedy, beam, grammar mask, physics reranking
  baselines.py      nearest-neighbour retrieval
  train.py          training loop, evaluation, one experiment end to end
  experiments.py    the full grid of runs behind every number below
scripts/
  eda.py            Task 1.2 statistics and figures
  run_experiments.py
  make_report.py    tables and charts from results/runs/*.json
notebooks/end_to_end.ipynb
tests/              unit tests for every module (pytest)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the 17 SYMBA .txt files in data/raw/ (link in the test document)
pytest -q                                   # unit tests
python scripts/eda.py                       # Task 1.2 statistics -> results/eda.json, results/figures/
python scripts/run_experiments.py --theory QED
python scripts/run_experiments.py --theory QCD
python scripts/make_report.py               # -> results/tables.md, results/figures/accuracy_*.png
```

Every run is seeded (Python, NumPy, PyTorch, split, augmentation draws). A finished run writes one JSON file with its config, training curve, and per-row test predictions, and is skipped on restart. The notebook runs the whole pipeline on a reduced budget in a few minutes on a laptop CPU.

## Approach

### Task 1.2: preprocessing and tokenization

| Step | What it does | Why |
| --- | --- | --- |
| Parse | `interaction : diagram : amplitude : squared` split into fields; the external particles (legs) are read from the interaction | The legs tell us which momentum belongs to which particle, which flavor abstraction and the physics checks need |
| Index normalization | MARTY dummy indices such as `%gam_31354` are renumbered per expression, then optionally replaced by their type (Lorentz, spinor, colour, adjoint, field) | Raw index numbers reach 32,781 and blow the QED input vocabulary up to 3,162 tokens. After renumbering it drops to 148, and with type classes to 63. The numbers carry no physics, only which slots are contracted together |
| Flavor abstraction | `mu`, `c`, `t`, ... become slot names `F0`, `F1` in leg order, including masses (`m_c` → `m_F0`); mapped back after decoding | In QED every charged fermion couples the same way apart from mass and charge, and the charge is already a number in the amplitude. So this is an exact symmetry: a round-trip test checks that nothing is lost |
| Canonical target | SymPy `cancel` plus content and term factoring, serialised as binary prefix (`add mul pow div`, integers as sign and digits) | Equal answers become identical strings. The QCD target length drops from 459 tokens on average (max 1,748) to 70 (max 91) |
| Grammar mask | At each decoding step only tokens that keep the prefix expression valid are allowed | Every output parses. The model's capacity goes on content, not syntax |
| Augmentation | Swap p₁↔p₂ and/or p₃↔p₄ in both input and target | A 2→2 amplitude is invariant under relabelling identical-role momenta. One random copy per row per epoch, so augmented runs get no extra gradient steps |

### Model and training (Specific Test 2.1/2.2)

An encoder-decoder Transformer (pre-LN, d=128, 4 heads, 2+2 layers, about 0.7M parameters), the **same for every variant**. Only the representation and decoding change between rows of the table. Settings: AdamW (lr 2e-3, weight decay 0.01), warmup plus cosine schedule, batch 8, no label smoothing (it caused underfitting at this data size), and early stopping on validation sequence accuracy. Epochs: 150 for QED, 100 for QCD. Seeds 0, 1 and 2 for the random and flavor splits; 5 group folds for held-out problems.

### Physics-verified decoding

Beam candidates are scored by checks that need **no ground truth**:

- **Real and non-negative** at physical phase-space points (|M|² is a probability).
- **Dimensionless:** the value is unchanged when all momenta and masses are scaled by λ, because a 2→2 |M|² has mass dimension 0 in four dimensions.
- **Coupling order 4:** tree-level 2→2 means |M|² ∝ g⁴. A coupling that is absent from the input must also be absent from the output.

The checker was validated on all 594 true answers before it was used. One exception is physics-motivated: positivity is skipped when there are two or more external gluons. Each row is a single diagram's term summed over gluon polarisations with −g_μν and no ghost subtraction, so it can be negative. 12 QCD rows are, and that is correct.

### Evaluation regimes

- **Random 80/10/10.** This is what the test asks for. I measured that 99.7% of QED and 100% of QCD test rows share a problem with training.
- **Held-out flavor.** Every row with a given quark or lepton on a leg is moved to test (QED: c, s, μ; QCD: c, s, b).
- **Held-out problems.** Rows are grouped by their canonical answer after flavor abstraction, minimised over the four momentum relabellings, giving 27 QED and 10 QCD groups. A group never crosses splits, and folds are fixed across models.

Baselines: nearest-neighbour retrieval on token 1–3-gram cosine similarity, once on the raw text and once on the physics encoding. Control: the same model trained on shuffled targets.

## Limitations

- **Tiny test sets.** 23–36 rows per random split and only 10 distinct QCD problems, so differences under about 10 points are mostly noise. That is why every number carries a Wilson interval and a seed or fold spread.
- **Held-out problems are not solved.** The physics ideas help a model handle new flavors, not derive new amplitudes. More distinct processes, not a bigger model, is the bottleneck.
- **The QCD grid uses 100 epochs**, which result 4 shows is too short. The 400-epoch rerun covers the full model and the flavor-abstraction model. The vanilla model, whose raw targets are about 6× longer, was not rerun at 400 epochs because of compute.
- **Early stopping uses validation exact-match accuracy** on 23–36 rows, which is noisy. Validation loss would be a steadier criterion; I kept the rule fixed across all runs rather than change it mid-grid.
- **Single generator, tree-level 2→2.** All data comes from MARTY, so the dimension and coupling-order rules assume tree-level 2→2. Loops and 2→3 need new rules.
- **Numerical equivalence is probabilistic.** 12 points at rtol 1e-6 could in principle accept a wrong rational function that happens to agree at those points. This is very unlikely but not impossible.
- **Compute.** CPU and one free GPU. There was no hyperparameter search beyond a few QED validation runs.
