# MFBO-TL

**Choosing a surrogate for multi-fidelity Bayesian optimisation in molecular and materials discovery**

Jaewook Lee, Ethan Errington, Christian D. Lorenz and Miao Guo

This repository contains the inputs, query histories, model implementations and analysis for the paper. The experiments compare neural networks and Gaussian processes under a shared budget for low-fidelity (LF) and high-fidelity (HF) evaluations. They cover nine molecular and materials benchmarks and 126 controlled LF conditions on Polarizability.

## Reproduce the paper

Use Python 3.12. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python reproduce.py --verify
```

After installation the analysis runs offline on a CPU. It reconstructs costs, incumbent regret and normalised area under the log-regret curve (nAUC) from 4,390,652 candidate selections in 17,964 searches. Saved scores are used only for comparison. Lower nAUC means faster progress.

| Results in `outputs/` | Contents |
|---|---|
| `figures/` | Main Figs. 1–5 and Supplementary Figs. 1–3 as PDFs |
| `table_1.csv` and `table_s1.csv` to `table_s6.csv` | All seven tables at manuscript precision |
| `scores.csv` and `benchmark_means.csv` | Per-seed scores and means, including the controls |
| `paired.csv`, `wilcoxon.csv` and `offset.csv` | Paired differences, confidence intervals and tests |
| `grid_nauc_scores.csv`, `ranking.csv` and `price.csv` | Ranking and LF price experiments |
| `composition_means.csv` and `frozen_summary.csv` | Shared shear-modulus candidates and LF substitutions |
| `scaling.csv` and `si_fit_counts.csv` | Per-fit scaling and full-search operation counts |

The expected nine-benchmark means are **0.396** for NN-base, **0.460** for GP-SV, **0.475** for GP-base and **0.513** for GP-DKL. Removing the additive LF offset from NN-base gives **0.500**.

`--verify` checks the input digests, regenerates all 410 farthest-point designs, compares 71 table rows with the manuscript and checks key numerical results. Use `--no-figures` for the numerical analysis alone. The default copies the vector schematic for Fig. 1 and draws the other seven figures from the analysis. With [Tectonic](https://tectonic-typesetting.github.io/) installed, `--tex` also rebuilds the schematic from [TikZ](figures/overview.tex). The first TeX run may download packages.

## Run the models

The optional training environment adds PyTorch, BoTorch, GPyTorch and RDKit. On Linux the first command selects a CPU build.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1
python -m pip install -r requirements.txt
python refit.py --pool FreeSolv --model NN-base --seed 42 --steps 2 --compare
python -m unittest discover -s tests
```

Omit `--steps 2` for a complete search. The optimiser starts from the candidate features and seed and refits from scratch at every decision. With `--compare` it reads the historical selections after the search and checks every candidate ID and fidelity. Separate diagnostics intentionally hold the observed candidates fixed.

See the [experiment guide](docs/reproduction.md) for all model names, control experiments, cost rules, profiling, frozen-design refits and numerical tolerances.

## Where the paper's archives live

| Manuscript reference | Files |
|---|---|
| Benchmark archive | [Candidate pools and sources](data/README.md), [shared structure index](data/elastic_index.csv), [preparation code](benchmarks/) |
| Matched analysis archive | [Recorded experiments](archive/), [search](refit.py), [models](models/), [statistics](study/) and [figures](figures/) |
| Offset analysis | The `control` runs in [the manifest](archive/runs.csv), [correction models](models/correction.py), [paired analysis](study/analysis.py) and [Supplementary Fig. 1](figures/figS1.py) |

The [software licence](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md) and [citation metadata](CITATION.cff) apply. Please cite the paper and the [original data sources](data/README.md#sources) when using these materials.
