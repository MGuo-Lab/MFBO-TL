# Experiment settings

[Reproduce the analyses](../README.md#reproduce-the-paper) from the saved data,
or refit a model with [the study runner](../runners/run_study.py). The commands
below assume the full CPU environment and start in the repository root.
For the archived inputs and the mapping to figures and tables, see
[the search archive](../results/nauc/README.md).

## Design and budgets

The same initial candidates are used for each seed across models. We draw one
candidate at random and use farthest-point sampling to complete the design.
We reserve the last two points for high-fidelity (HF) evaluations.
Each HF call costs one unit. A low-fidelity (LF) call costs `rho`.
The initial LF count is `max(2, int(0.05 * B_init / rho))`. Each HF-only arm
uses the same two initial HF points.

| Pools | Design parameter B_init | Scoring limit B | Primary seeds |
|---|---:|---:|---|
| FreeSolv | 50 | 30 | 42–81 |
| COFs, Polarizability, HOPV15 | 30 | 30 | 42–81 |
| Matbench-Gap, ExptGap-PBE, three elasticity pools | 20 | 30 | 42–81 |
| Branin and Park | 50 | 50 | 42–81 |
| Controlled Polarizability grid | 10 | 50 | 42–51 |

After initialisation, the schedule assigns `floor(1/rho)` LF evaluations before
each HF evaluation. A candidate is eligible once per fidelity. The schedule
allows an LF observation of the candidate that later supplies an HF measurement.

Some 30-unit windows were taken from longer searches. An HF call that would
finish beyond the window and any later calls fall outside the analysis.
Other searches spent the remaining budget on affordable LF calls. The
[schedule implementation](../study/schedule.py) preserves these decisions,
including rounding at the end of a run. On Park-Fav, LF candidates run out at
49.6 units. We count each distinct LF evaluation once and carry regret to 50.

## Models and refits

```bash
python runners/run_study.py --pool HOPV15 --models NN-base --seeds 42 --check networks
python runners/run_study.py --pool COFs --models "Random HF" --seeds 42 --check gp
python runners/run_study.py --pool Branin-Unfav --models GP-base GP-SV GP-DKL SFGP --seeds 42 --check gp
python runners/run_study.py --pool cell_00 --models NN-base --seeds 42 --check grid
```

Each selection fits a fresh surrogate. Multi-fidelity methods choose the
candidate with the lowest HF predictive mean for HF evaluations. Their LF
policy also uses the HF prediction. The default LF policy is greedy for the
networks and expected improvement (EI) for the GPs.

| Model | Fitting configuration |
|---|---|
| NN-base | Joint learning for 300 epochs, equal LF and HF loss weights, fixed LF prediction in the HF loss |
| NN-PtJ | 100 LF pretraining epochs followed by 100 joint epochs |
| NN-E2E | 300 epochs, both losses update the LF network |
| NN-SPS | 200 joint epochs with a penalty on first-layer weight differences |
| NN-MMD | 200 LF pretraining epochs then 100 epochs with a distribution alignment penalty |
| GP-base | Exact multi-fidelity GP with unit-cube inputs and pooled target standardisation |
| GP-SV | Variational GP with up to 100 trainable inducing locations |
| GP-DKL | Exact GP with a learned 16-dimensional feature map |
| SFGP | HF-only exact GP with unit-cube inputs and EI |
| Random HF | Uniform sampling without replacement at HF |

The [network implementations](../src/benchmark.py) and [Bayesian linear head](../runners/run_tl.py)
give all training parameters. [The study GP implementations](../src/study_gp.py)
use [the kernel definitions](../src/baselines.py). GP-SV and GP-DKL use latent
predictive uncertainty and full-batch Adam. After 300 steps, training stops
when the mean loss improves by less than 0.001 between successive 50-step
windows or at 2,000 steps. The GP selection code resolves tied EI scores in
log space and then uses the descriptors and persistent source row index.

`--check GROUP` selects the corresponding window convention and checks the
full cost and regret history, nAUC and any available candidate indices after
the refit. The runner computes predictions and selections from the candidate
pool independently of the archive. The recorded trajectory is read only for
comparison. Results appear under
`outputs/searches/<group>/<pool>/<model>/<head>-<policy>-B<budget>/<seed>/`.
`queries.csv` gives the initial batch (`L0` and `H0`), subsequent calls (`L` and
`H`), row index, observed objective, individual and cumulative cost and simple
regret. `summary.csv` gives the settings, nAUC and final regret.

The archived computations used Python 3.9 with NumPy 1.26.4 and Python 3.12
with NumPy 2.0.2. The current environment uses Python 3.12. Numerical differences
between machines can change optimiser convergence or a candidate choice.
Use the saved records for exact reconstruction of the reported statistics.

## Supplementary experiments

```bash
python runners/run_study.py --pool HOPV15 --models NN-base --lf EI --check matched
python runners/run_study.py --pool Branin-Unfav --models GP-base --lf greedy --check matched
python runners/run_study.py --pool HOPV15 --head offset-only --check ablation
python runners/run_study.py --pool Matbench-Gap --models NN-PtJ --lf PI --seeds 42 --check portfolio
```

- **Matched LF policies** use NN-base with EI and GP-base with greedy acquisition alongside the primary runs. The GP-base greedy fit for FreeSolv seed 49 stopped at cost 21.5. Supplementary Fig. 1 uses 39 complete GP pairs there and 40 NN pairs. The comparison between models uses 39 seeds shared by all four arms. The primary analysis retains 40 seeds.
- **Head ablations** use `--head random`, `scalar`, `offset-only`, `input-only` or `HF-only` for NN-base on the nine main pools with seeds 42–81.
- **LF acquisition policies** use `--lf greedy`, `EI`, `PI`, `LCB`, `MES` or `TS` for each of the five networks on 13 pools and seeds 42–61. The portfolio runs use a 20-unit window on Matbench-Gap. The other limits are unchanged.
- **Controlled conditions** use `cell_00` through `cell_125`. Each run starts with five LF and two HF observations and ends with 249 LF and 25 HF observations including the design. To regenerate the LF values in a separate directory run `python -m benchmarks.grid --outdir outputs/grid_cells`.

## Scoring and inference

[The scoring routine](../study/metrics.py) integrates the best observed HF
regret as a step function over cumulative cost. With median pool regret `m`
and `e = 0.01 m`, the height is `log1p(regret/e) / log1p(m/e)`. Divide the area
by the duration from the end of the initial design to the budget. A search
at the optimum throughout scores zero. The common-window sensitivity starts
the HF-only arms at the end of the multi-fidelity design.

[The analysis](../study/analyse.py) pairs seeds and weights benchmarks equally.
Positive GP-minus-NN-base margins favour NN-base. Supplementary Table 7 uses
20,000 paired percentile bootstrap resamples. Its pooled comparisons preserve
seed blocks across benchmarks. Two-sided signed-rank tests discard zeros after
rounding paired differences to 12 decimals. Holm adjustment covers 13 tests
for each GP. Within-model EI versus greedy intervals use 200,000 resamples.
The matched between-model comparisons and the exploratory group contrasts
use 20,000. The resampling seeds and ordering are fixed in the analysis code.

For Fig. 3, nAUC covers 2.5 to 50 units. Each of the 126 conditions supplies a
mean over ten seeds for each surrogate. Spearman correlations compare these
means with top-10 overlap and the manifest R². Absolute margins up to
`1e-12` count as ties. Supplementary Table 12 splits the scoring window at
26.25. Supplementary Fig. 5 uses final regret divided by the HF range.

## Computational cost

```bash
python runners/profile_compute.py --study
```

The profiler records one fit and one whole-pool prediction at five training
fractions for seeds 42 and 43. It writes `outputs/profiles/flop_profile.csv`.
The profiling limits are 50 units for FreeSolv and the synthetic pools, 20
for Matbench-Gap and 30 for COFs, Polarizability and HOPV15. Fit counts can
vary with numerical convergence. The analysis interpolates the archived
median costs across training sizes and sums over the schedule.

## Your own candidate pool

Save one row per candidate in `data/my_pool.csv`, with the two objective
columns `HF` and `LF` and numeric descriptors `f0`, `f1` and so on. Register the
following entry in `PAPER` in [src/pools.py](../src/pools.py).

```python
'MyPool': {'csv': 'my_pool.csv', 'cost_ratio': 0.1, 'use_smiles': False,
           'negate': False, 'budget': 30, 'init_budget': 30},
```

Set `negate` to `True` when larger objective values are preferred. Run
`python runners/run_study.py --pool MyPool --models NN-base GP-base --seeds 42`.
Omit `--check` for new datasets.
