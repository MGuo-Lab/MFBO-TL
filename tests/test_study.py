"""Check the cost integral, archive, sensitivity analyses and paper tables."""

import numpy as np
import pandas as pd
import pytest

from study import analyse, records
from study.metrics import DATA, GP, GROUPS, MAIN, MODELS, ORDER, SURROGATES, load, nauc


def test_step_integral():
    # A completed query changes only the area to its right.
    assert nauc([2, 4], [10, 0], 6, 10) == pytest.approx(0.5)
    assert nauc([2, 4], [10, 0], 6, 10, 3) == pytest.approx(1 / 3)
    assert nauc([2, 4], [10, 0], 4, 10) == pytest.approx(1)
    assert nauc([2], [10], 5, 10) == pytest.approx(1)
    assert nauc([2], [20], 5, 10) > 1
    assert nauc([2], [0], 5, 10) == 0


@pytest.mark.parametrize(
    "t,y", [([2, 1], [1, 0]), ([2, 3], [0, 1]), ([2], [np.nan]), ([2], [1, 2]), ([], [])]
)
def test_invalid_trajectory(t, y):
    with pytest.raises(ValueError):
        nauc(t, y, 5, 1)


def test_archive():
    records.verify()
    metadata = pd.concat([pd.read_csv(DATA / f"{g}.csv") for g in GROUPS])
    assert len(metadata) == 25919
    assert metadata.has_indices.sum() == 10819
    runs = metadata[metadata.variant == "primary"]
    assert set(runs.model) == set(MODELS)
    assert set(runs.pool) == set(ORDER)
    assert all(
        set(group.seed) == set(range(42, 82)) for _, group in runs.groupby(["pool", "model"])
    )
    assert runs[runs.pool.isin(MAIN)].budget.eq(30).all()
    grid = metadata[metadata.variant == "grid"]
    assert grid.pool.nunique() == 126
    assert set(grid.model) == set(SURROGATES)
    assert all(
        set(group.seed) == set(range(42, 52)) for _, group in grid.groupby(["pool", "model"])
    )


def test_record_export(tmp_path):
    for pool, has_ids in [("HOPV15", True), ("COFs", False)]:
        file = tmp_path / (pool + ".csv.gz")
        records.export("networks", file, pool, "NN-base", 42)
        data = pd.read_csv(file)
        assert data.candidate.notna().eq(has_ids).all()
        assert data.objective.notna().eq(has_ids).all()
        assert data.step.iloc[0] == 0
        assert data.cost.sum() == pytest.approx(data.cumulative_cost.iloc[-1])


def test_grid_schedule():
    row, t, y, ids = next(load("grid"))
    _, high, _, _ = records.expand(row, t, y, ids)
    assert (sum(high), sum(~high)) == (25, 249)
    assert t[0] == 2.5
    assert row.budget == 50
    assert t[np.where(np.diff(t) > 0.75)[0][-1] + 1] == pytest.approx(48.5)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    path = tmp_path_factory.mktemp("results")
    analyse.main(path)
    return path


def test_paper_tables(results):
    tables = sorted((DATA / "reference").glob("*table_*.csv"))
    assert len(tables) == 10
    for path in tables:
        pd.testing.assert_frame_equal(
            pd.read_csv(results / path.name),
            pd.read_csv(path),
            check_exact=False,
            atol=1e-10,
            rtol=1e-9,
            obj=path.name,
        )


def test_paired_tests_and_controls(results):
    margins = pd.read_csv(results / "supp_table_07.csv")
    assert margins.p_holm.notna().sum() == 39
    assert (margins.dropna().p_holm >= margins.dropna().p).all()
    assert (margins.query("pool=='HOPV15'").p_holm < 0.001).all()
    subset = margins.query("pool=='nine'").set_index("model")
    np.testing.assert_allclose(
        subset.loc[GP, "difference"], [0.035547, 0.021239, 0.075473], atol=5e-7
    )
    matched = pd.read_csv(results / "matched_acquisition.csv")
    assert matched.loc[matched.pool == "FreeSolv", "n"].eq(39).all()
    assert matched.loc[matched.pool != "FreeSolv", "n"].eq(40).all()
    grid = pd.read_csv(results / "grid_comparisons.csv")
    main = grid.query("metric=='nAUC'").set_index("comparator").loc[GP]
    assert main.nn_lower.tolist() == [114, 77, 83]
    assert main.tie.eq(0).all()
    assert (main.nn_lower + main.tie + main.gp_lower).eq(126).all()
    parts = pd.read_csv(results / "supp_table_12.csv")
    np.testing.assert_allclose((parts.first_half + parts.second_half) / 2, parts.nAUC)
    profile = pd.read_csv(results / "fit_ratios.csv").set_index("benchmarks")
    assert profile.loc["five", "crossover"] == pytest.approx(26.9273, abs=0.0001)
