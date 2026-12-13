"""Optional optimiser tests for the full CPU environment."""

from types import SimpleNamespace

import numpy as np
import pytest

from study.metrics import ROOT

pytest.importorskip("torch")
pytest.importorskip("botorch")
import study_gp


def test_underflow_and_ties():
    pool = SimpleNamespace(X=np.array([[2], [1], [1]]), candidate_ids=np.array([2, 1, 0]))
    # The two larger means have smaller improvement even if raw EI is zero.
    std = np.ones(3)
    assert study_gp.pick_ei(np.array([50.0, 70.0, 80.0]), std, 0, [], pool) == 0
    mean = np.full(3, 50.0)
    assert study_gp.pick_ei(mean, std, 0, [], pool) == 2
    assert study_gp.pick_ei(mean, std, 0, [2], pool) == 1
    with pytest.raises(ValueError):
        study_gp.pick_ei(mean, std, 0, [0, 1, 2], pool)


def test_random_hf_replay(tmp_path):
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "runners" / "run_study.py"),
            "--pool",
            "COFs",
            "--models",
            "Random HF",
            "--out",
            str(tmp_path),
            "--check",
            "gp",
        ],
        check=True,
    )
