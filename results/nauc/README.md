# nAUC search archive

Each row in a metadata CSV indexes one search in its matching NPZ file.
Seed numbers are paired within each benchmark or controlled condition.
Some experiments reuse runs, so the row count describes records across analyses.

| Group | Records | With candidate indices | Seeds | Design |
|---|---:|---:|---|---|
| [networks](networks.csv) | 2,600 | 1,200 | 42–81 | Five neural networks on 13 pools |
| [gp](gp.csv) | 2,600 | 2,600 | 42–81 | Three MFGPs, SFGP and random HF on 13 pools |
| [grid](grid.csv) | 10,080 | 3,780 | 42–51 | Eight surrogates on 126 controlled conditions |
| [matched](matched.csv) | 1,039 | 1,039 | 42–81 | NN-base with EI and GP-base with greedy LF acquisition |
| [ablation](ablation.csv) | 1,800 | 1,800 | 42–81 | Five NN-base controls on nine pools |
| [portfolio](portfolio.csv) | 7,800 | 400 | 42–61 | Six LF policies for five networks on 13 pools |

[profiles.csv](profiles.csv) contains 720 separate measurements of fitting
and prediction costs for eight models, nine pools, five training fractions
and seeds 42 and 43. [The grid manifest](../grid/grid_manifest.csv) describes
the controlled LF sources. [The data guide](../../data/README.md) defines
the objectives and input features.

## Read or export records

Run these commands at the repository root.

```bash
python -m study.records verify
python -m study.records gp --pool COFs --model GP-base --seed 42 --out outputs/cofs.csv
python -m study.records grid --pool cell_00 --out outputs/cell_00.csv.gz
python -m study.records portfolio --variant PI --out outputs/pi.csv.gz
```

The reader also provides NumPy arrays directly.

```python
from study.metrics import load, median_regret, nauc, objectives
from study.records import expand

row, cost, regret, indices = next(load("gp"))
hf = objectives(row.pool)[:, 0]
score = nauc(cost, regret, row.budget, median_regret(hf))
step, is_hf, price, observed = expand(row, cost, regret, indices)
print(row.pool, row.model, row.seed, score)
```

- `pool`, `model`, `seed` and `variant` identify a record within a group. `budget` is in HF units. An HF observation costs one unit and an LF observation costs `rho`.
- The NPZ arrays `cost` and `regret` concatenate the records in CSV order. `length` counts states. The first state follows the initial batch of `initial_lf` LF and `initial_hf` HF observations. Each later state follows one evaluation. Differences in expenditure identify its fidelity.
- `candidate` contains `length + initial_lf + initial_hf - 1` entries per record. Each index refers to the original candidate order, starting at zero. The initial LF entries precede the initial HF entries. The first batch shares the post-design cost and regret in the export.
- `has_indices=0` marks runs for which the original candidate log was unavailable. These 15,100 records store `-1` in the index array. The CSV export leaves the candidate and observed objective blank. They support score and cost analyses, but the exact queried candidates cannot be inferred from regret. Every HOPV15 search used in Supplementary Table 9 has its original indices.
- `log_ei_replay=1` marks the 71 benchmark and five grid histories recomputed after resolving numerical ties in expected improvement. These entries replace the affected histories and contribute once each.
- `final_regret` and `nAUC` are reference values. [The scoring code](../../study/metrics.py) recomputes them from the stored states and the HF pool. The figures and tables use the recomputed values.

## Paper outputs

[The reference directory](reference/) contains PDFs and table CSVs produced by
`python reproduce.py`. The script also writes intermediate results to `outputs/study/`.

| Paper item | Numerical outputs |
|---|---|
| [Fig. 1](reference/figure1.pdf) and [Table 1](reference/table_01.csv) | `table_01.csv`, `supp_table_06.csv`, `supp_table_08.csv` |
| [Fig. 2](reference/figure2.pdf) and [Supplementary Fig. 4](reference/supp_figure4.pdf) | `regret_curves.csv`, `scores.csv` |
| [Fig. 3](reference/figure3.pdf) | `grid_nauc_scores.csv`, [grid comparisons](reference/grid_comparisons.csv) |
| [Fig. 4](reference/figure4.pdf) | `shortlists.csv`, `ranking_margins.csv`, `rank_correlations.csv` |
| [Fig. 5](reference/figure5.pdf) and [Supplementary Fig. 3](reference/supp_figure3.pdf) | `fit_discovery.csv`, `fit_scaling.csv`, `fit_ratios.csv`, `supp_fig_03.csv` |
| [Supplementary Fig. 1](reference/supp_figure1.pdf) | `supp_fig_01.csv`, `ei_minus_greedy.csv`, `matched_acquisition.csv` |
| [Supplementary Fig. 2](reference/supp_figure2.pdf) | `supp_fig_02.csv`, `portfolio_pooled.csv` |
| [Supplementary Fig. 5](reference/supp_figure5.pdf) | `grid_final_scores.csv`, `grid_comparisons.csv` |
| Supplementary Tables [4](reference/supp_table_04.csv) and [5](reference/supp_table_05.csv) | Feature and prediction-path ablations |
| Supplementary Tables [6](reference/supp_table_06.csv) and [7](reference/supp_table_07.csv) | Baselines, paired differences, bootstrap intervals, signed-rank tests and Holm-adjusted P values |
| Supplementary Table [8](reference/supp_table_08.csv) | Ranking deficits, `leave_one_out.csv` and `benchmark_sets.csv` |
| Supplementary Tables [9](reference/supp_table_09.csv) and [10](reference/supp_table_10.csv) | HOPV15 outcomes, `group_contrasts.csv`, `baseline_comparisons.csv` and `checkpoints.csv` |
| Supplementary Tables [11](reference/supp_table_11.csv) and [12](reference/supp_table_12.csv) | Synthetic settings, grid scoring windows and sensitivity to final regret |

The top panel of Fig. 1 uses the supplied [TikZ source](../../study/plots/overview.tex)
and its [rendered PDF](../../study/plots/overview.pdf). All numerical panels
are drawn by [the plotting scripts](../../study/plots/) from regenerated CSVs.
