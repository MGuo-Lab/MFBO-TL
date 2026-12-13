# MFBO-TL

Code and data for **Surrogate choice and the limits of global correlation in
multi-fidelity Bayesian optimisation for molecular and materials discovery**
by Jaewook Lee, Ethan Errington, Christian D. Lorenz and Miao Guo.

We compare five neural networks, three Gaussian processes and two high-fidelity
baselines. The primary score is the normalised area under the log-regret curve
(nAUC). A lower score means the search found better candidates earlier at a
given evaluation budget.

- [Candidate pools and data sources](data/README.md) cover nine molecular and materials benchmarks and four synthetic benchmarks.
- [126 controlled LF sources](data/grid_cells/) share the Polarizability candidates and HF values. The [manifest](results/grid/grid_manifest.csv) gives the settings.
- [Search records](results/nauc/README.md) contain 25,919 records across the main and supplementary analyses, including overlapping controls. All contain the seed, evaluation schedule, costs, simple regret and nAUC. Original candidate indices survive for 10,819 records. The other 15,100 have no recorded indices.
- [Figure PDFs and numerical tables](results/nauc/reference/) can be read directly. The [experiment guide](docs/experiments.md) gives model settings and refit commands.

## Reproduce the paper

Use Python 3.12 on Linux. The analysis was tested on Ubuntu 24.04 with a CPU.
The repository includes the numerical inputs and the schematic for Fig. 1a.
After installation the analysis runs offline, without training models or installing TeX.

```bash
git clone https://github.com/MGuo-Lab/MFBO-TL.git
cd MFBO-TL
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python reproduce.py --verify
```

The command checks the cost schedules, replays the available candidate indices,
recomputes nAUC from the trajectories and writes five main and five supplementary
figures, Table 1, Supplementary Tables 4–12 and the supporting CSVs to
`outputs/study/`. Use `--tables-only` to skip the PDFs or `--out PATH` to change
the output directory.

Two checks on the output are a mean nAUC of **0.5106** for NN-base across the
nine main benchmarks and lower mean nAUC for NN-base in **114, 77 and 83** of
the 126 conditions compared with GP-base, GP-SV and GP-DKL, respectively.
See [the output guide](results/nauc/README.md#paper-outputs) for the file names.

## Inspect one search

```bash
python -m study.records networks --pool HOPV15 --model NN-base --seed 42 --out outputs/queries.csv
```

Each CSV row gives one evaluation. The initial batch shares step zero. The
`candidate` field is the zero-based row index in the corresponding pool.
For older runs without indices, `candidate` and `objective` are empty.
All refits made with the current runner save both fields as `idx` and `observed`.

## Refit a model

Install the CPU build of PyTorch and the additional packages in the same environment.

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python runners/run_study.py --pool Branin-Unfav --models NN-base --seeds 42 --check networks
```

This runs a complete search and compares its expenditure, regret trajectory
and nAUC with the archive. The reference score is **0.186563753**.
The runner writes a query log and a summary to `outputs/searches/`.
See [all refit options and controls](docs/experiments.md) for additional examples.

## Tests and earlier results

```bash
python -m pip install pytest
python -m pytest -q
```

The [v1.0.0 tag](https://github.com/MGuo-Lab/MFBO-TL/tree/v1.0.0)
preserves the earlier attainment study. Its scripts and records remain available
via `python reproduce_legacy.py`, [the earlier experiment guide](docs/legacy-experiments.md)
and `requirements-v1.txt` for the original Python 3.9 environment.

## Citation and licence

Please cite the [software](CITATION.cff) and the [sources of the data](data/README.md#sources)
you use. Code is distributed under the [MIT licence](LICENSE). Third-party
materials retain their source terms, listed in [the notices](THIRD_PARTY_NOTICES.md).
