# Experiment guide

Use the environment in the [README](../README.md). The default analysis reads immutable records. The optional training commands write new files under `outputs/refits/`. Both commands accept `--out PATH`.

## Search manifest

Each row of [runs.csv](../archive/runs.csv) identifies one search by `suite,pool,model,seed`. The row order and `length` delimit the flat `candidate` and `high` arrays in `archive/queries.npz`. IDs are zero-based row positions in the corresponding candidate CSV. A true bit means HF. The first `initial` entries form the initial design. They include the last two farthest points at HF. A candidate can be measured once at each fidelity.

| Suite | Searches | Seeds | Scope |
|---|---:|---|---|
| `benchmark` | 3,600 | 42–81 | Nine pools, eight multi-fidelity models and two HF baselines |
| `control` | 3,960 | 42–81 | Eleven component and predictor controls on each pool |
| `grid` | 10,080 | 42–51 | 126 LF conditions, eight models, 124 distinct LF rankings |
| `reference` | 60 | 42–51 | Original Polarizability LF values with four primary models and both HF baselines |
| `price` | 200 | 122–161 | Two LF prices for NN-base and GP-base, plus SFGP |
| `tie` and `tie-grid` | 59 and 5 | Selected paths | First eligible EI maximum for the numerical tie sensitivity |

The 17,840 nonempty `nAUC` entries are independent checks on the scores recovered from the selections. The reference and tie records have no saved score in the manifest. All 17,964 scores are recomputed. To inspect one sequence after installing the analysis dependencies, run this example in Python from the repository root.

```python
from study.records import history, trajectory

run, ids, high = next(history())
cost, regret = trajectory(run, ids, high)
print(run, ids[:run.initial], cost, regret)
```

The [candidate table](../data/README.md) lists the exact pool names and directions. `Matbench-Gap` appears as Matbench-gap in the paper. Model inputs in `data/features.npz` use pool names as keys and share key `grid` for the controlled and reference searches. `python -m benchmarks.features` recomputes the feature arrays and FreeSolv alkane membership with RDKit in the training environment.

## Run a new search

Use the suite, pool, model and seed from any manifest row. Each example below selects candidates from model predictions. The first command trains the complete FreeSolv search. For a shorter test, append `--steps 2`.

```bash
python refit.py --pool FreeSolv --model NN-base --seed 42 --compare
python refit.py --suite control --pool FreeSolv --model "input only" --seed 42 --compare
python refit.py --suite grid --pool cell_00 --model NN-base --seed 42 --compare
python refit.py --suite reference --pool Polarizability --model GP-base --seed 42 --compare
python refit.py --suite price --pool Polarizability --model NN-base@0.5 --seed 122 --compare
```

| Models and controls | Implementation |
|---|---|
| NN-base, NN-PtJ, NN-E2E, NN-SPS, NN-MMD | [Neural training](../models/networks.py) followed by the [Bayesian linear correction](../models/correction.py) |
| GP-base, GP-SV, GP-DKL, SFGP | [GP fitting and EI ties](../models/gp.py) and [kernels](../models/kernels.py) |
| `Random HF`, `HF-only` | Uniform sampling without replacement and a greedy HF-only network |
| `input only`, `offset only`, `offset refit` | Remove the offset, remove the LF regression input, or refit the original head |
| `random`, `learned-only`, `random-only` | Replace learned features, or remove both LF prediction terms and retain learned or random features |
| `NN+BLR`, `NN+GP`, `GP+BLR`, `GP+GP` | Cross a neural or GP LF predictor with scalar BLR or a [residual GP](../models/controls.py) |

Training uses one CPU thread. At each LF decision the models maximise expected improvement (EI) on the HF objective. At each multi-fidelity HF decision they minimise the predicted mean on the signed scale. SFGP uses EI at HF. The neural models use first-index EI ties. The primary GPs break numerical ties by log EI, descriptor order and source row ID. The tie sensitivity changes the affected histories only.

## Costs and statistics

HF costs one unit. Each LF query costs `rho`. After the initial design each full cycle has `floor(1/rho)` LF queries followed by one HF query. The benchmark budget is 30. The controlled budget is 50 and its last HF query finishes at 48.5. LF-only tails cannot change the incumbent. Some control, price and reference paths stop at the optimum or the last relevant HF query.

[Scoring](../study/records.py) integrates the left-step curve between the end of initialisation and the budget. The transformed regret is `log1p(regret / (0.01 × median_pool_regret)) / log(101)`. The final incumbent persists to the budget. We divide the integral by the duration. The price comparison uses a common start of 3.5 and reprices the same recorded selections. HF-only sensitivity scores start at the corresponding multi-fidelity initial cost.

[Paired analyses](../study/analysis.py) average within seed before resampling 20,000 seed blocks. Equal weighting of seven objectives first averages the three shear sources. The signed-rank tests use nine-way Holm adjustment separately for each GP. The 126 conditions remain fixed during grid resampling. [Diagnostics](../study/diagnostics.py) also reproduce the 124-ranking sensitivity, rank comparisons, composition-level results and operation counts.

## Fixed-observation diagnostics

```bash
python refit.py --diagnostic profile --pool FreeSolv --model NN-base --seed 42 --compare
python refit.py --diagnostic swap --pool Elastic-CHGNet --model NN-base --seed 42 --compare
```

The profile command refits at five updates along a benchmark path. [profiles.csv](../archive/profiles.csv) holds 7,200 pairs of fit and prediction counts from four models, nine pools, 40 seeds and five stages. The [counting formulas](../models/flops.py) supplement PyTorch's counter. The analysis interpolates stage medians to estimate totals.

The swap command fixes observations and initial weights at 13 adaptive HF decisions, then substitutes each of three LF sources. [frozen.csv](../archive/frozen.csv) contains 4,680 predictions across 1,560 decisions and 120 designs. Ordering comparisons use the 355 decisions where both targets are still unseen, averaging fractions within seed first.

## Verification scope

The saved paths preserve the reported choices across hardware and library changes. Floating-point differences, especially near acquisition ties or convergence thresholds, can change a fresh search. The offset refit reproduced 358 of 360 archived NN-base prefixes, as reported in Supplementary Note 5. A comparison failure records the new search CSV and reports the first disagreement.

Candidate IDs, fidelities, ranks and FLOP counts are compared exactly. For the single-precision neural predictions in the swap diagnostic the absolute tolerance is 0.0001 GPa. In the seed 42 CHGNet check all 39 decisions and target rankings agreed, with a maximum prediction difference of 0.00006 GPa.

The [expected tables](../tests/expected/) are transcriptions of the manuscript at display precision, with plain-text mathematical labels. Only verification reads them. `python -m unittest discover -s tests` covers scoring, sampling, weighting and consistency. The model checks run when the training dependencies are installed.
