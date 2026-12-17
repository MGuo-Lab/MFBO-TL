"""Optional tests in the full CPU training environment."""

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np


@unittest.skipUnless(
    importlib.util.find_spec("botorch"), "Install requirements.txt to test training"
)
class ModelTests(unittest.TestCase):
    def test_gp_ties(self):
        from models.gp import pick_ei

        x = np.array([[0.0], [0.0], [1.0]])
        pool = SimpleNamespace(X=x, candidate_ids=np.array([8, 5, 3]))
        self.assertEqual(pick_ei(np.zeros(3), np.ones(3), 0, [], pool), 1)
        self.assertEqual(pick_ei(np.zeros(3), np.ones(3), 0, [1], pool), 0)

    def test_fresh_steps(self):
        import torch

        from refit import design, saved, search

        torch.set_num_threads(1)
        for suite, name in [
            ("benchmark", "NN-base"),
            ("benchmark", "GP-base"),
            ("control", "input only"),
        ]:
            with self.subTest(model=name):
                args = design(suite, "FreeSolv", name, 42)
                ids, high = search(*args, steps=2)
                ref, fidelity = saved(args[0])
                np.testing.assert_array_equal(ids, ref[: len(ids)])
                np.testing.assert_array_equal(high, fidelity[: len(ids)])


if __name__ == "__main__":
    unittest.main()
