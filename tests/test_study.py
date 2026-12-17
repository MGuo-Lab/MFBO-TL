"""Independent unit checks for the scoring, data conventions and resampling."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from models.correction import fps
from study.analysis import ci, seven
from study.records import MAIN, history, integral, median, targets, trajectory


class ScoreTests(unittest.TestCase):
    def test_left_steps_and_last_incumbent(self):
        # The first incumbent has unit transformed regret from cost 2 to 5.
        self.assertAlmostEqual(integral([2, 5], [3, 0], 3, 10), 3 / 8)
        self.assertAlmostEqual(integral([2, 5], [3, 0], 3, 10, 4), 1 / 6)
        self.assertAlmostEqual(integral([2, 5], [3, 3], 3, 10), 1.0)

    def test_early_optimum(self):
        self.assertEqual(integral([2], [0], 1, 50), 0.0)

    def test_invalid_times_and_regrets(self):
        for times, regrets in [([2, 1], [3, 0]), ([2, 3], [0, -1]), ([2], [np.nan]), ([2, 3], [2])]:
            with self.assertRaises(ValueError):
                integral(times, regrets, 1, 10)

    def test_real_search(self):
        r, ids, hi = next(history())
        t, y = trajectory(r, ids, hi)
        self.assertAlmostEqual(integral(t, y, median(r.pool), r.budget), r.nAUC, places=12)
        self.assertTrue((np.diff(y) <= 0).all())
        self.assertAlmostEqual(t[0], 2 + (r.initial - 2) * r.rho)

    def test_repeated_or_invalid_candidates(self):
        r = SimpleNamespace(pool="FreeSolv", initial=2, rho=0, budget=3)
        for ids in [[0, 1, 0], [0, 1, 640], [0, 1, -1]]:
            with self.assertRaises(ValueError):
                trajectory(r, np.array(ids), np.ones(3, dtype=bool))

    def test_cross_fidelity_repeat_is_allowed(self):
        r = SimpleNamespace(pool="FreeSolv", initial=3, rho=0.5, budget=4.5)
        hi = np.array([False, True, True, False, False, True])
        ids = np.array([0, 1, 2, 1, 2, 0])
        times, _ = trajectory(r, ids, hi)
        np.testing.assert_allclose(times, [2.5, 4.5])
        with self.assertRaises(ValueError):
            trajectory(r, ids, np.array([False, True, True, True, False, False]))


class DesignTests(unittest.TestCase):
    def test_farthest_point_without_replacement(self):
        x = np.arange(5).reshape(-1, 1)
        self.assertEqual(fps(x, 3, 0).tolist(), [4, 0, 2])

    def test_pooled_weighting(self):
        index = pd.MultiIndex.from_product([MAIN, [42, 43]], names=["pool", "seed"])
        frame = pd.DataFrame({"v": np.repeat([0] * 6 + [1, 2, 3], 2)}, index=index)
        combined = seven(frame)
        self.assertEqual(len(combined), 14)
        self.assertAlmostEqual(combined.v.mean(), 2 / 7)

    def test_bootstrap(self):
        np.testing.assert_allclose(ci(np.full(10, 0.2)), [0.2] * 3)
        with self.assertRaises(ValueError):
            ci([1.0, np.nan])

    def test_objective_directions(self):
        np.testing.assert_allclose(
            targets("Polarizability")[0], targets("cell_00")[0], atol=1e-12, rtol=0
        )
        for p in MAIN[6:]:
            self.assertAlmostEqual(targets(p)[0].min(), -292)


if __name__ == "__main__":
    unittest.main()
