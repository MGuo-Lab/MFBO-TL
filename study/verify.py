"""Verify inputs, manuscript tables and the main reported results independently."""

import csv
import hashlib

import numpy as np
import pandas as pd

from .records import (
    ARCHIVE,
    BASELINES,
    DATA,
    GP,
    MAIN,
    POOLS,
    PRIMARY,
    ROOT,
    history,
    targets,
)


def inputs():
    manifest = (ARCHIVE / "SHA256SUMS").read_text().splitlines()
    for entry in manifest:
        digest, name = entry.split(maxsplit=1)
        path = ROOT / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Input checksum failed for {name}")
    with np.load(DATA / "features.npz", allow_pickle=False) as arrays:
        for p in [*MAIN, "grid"]:
            x = arrays[p]
            pool = "Polarizability" if p == "grid" else p
            if (
                x.shape != (len(targets(pool)[0]), 14 if p == "COFs" else 10)
                or not np.isfinite(x).all()
            ):
                raise ValueError(f"Invalid features for {p}")
        from models.correction import fps

        starts = {}
        for r, ids, _ in history():
            name = "grid" if r.budget == 50 else r.pool
            key = name, r.seed
            if key not in starts:
                count = 7 if name == "grid" else POOLS[name][2] + 2
                starts[key] = fps(arrays[name], count, r.seed)
            sel = starts[key]
            if not np.array_equal(ids[: r.initial], np.r_[sel[: r.initial - 2], sel[-2:]]):
                raise ValueError(f"Incorrect farthest-point start for {r}")
    print(f"Verified {len(manifest)} input checksums and {len(starts)} farthest-point designs.")


def compare_table(expected, actual):
    with expected.open(encoding="utf-8") as f:
        a = list(csv.reader(f))
    with actual.open(encoding="utf-8") as f:
        b = list(csv.reader(f))
    if len(a) != len(b):
        raise ValueError(f"Wrong row count in {actual.name}")
    for i, (left, right) in enumerate(zip(a, b), 1):
        if left != right:
            raise ValueError(
                f"{actual.name}, row {i} differs from the manuscript. Expected {left}, found {right}."
            )
    return len(a) - 1


def check(out, matches, figures):
    tables = ["table_1.csv", *[f"table_s{i}.csv" for i in range(1, 7)]]
    n = sum(compare_table(ROOT / "tests" / "expected" / t, out / t) for t in tables)
    if matches != 358:
        raise ValueError(f"{matches}/360 exact offset refit paths")

    def read(name):
        return pd.read_csv(out / (name + ".csv"))

    sizes = read("scores").groupby("suite").size().to_dict()
    if sizes != dict(
        benchmark=3600, control=3960, grid=10080, reference=60, price=200, tie=59, **{"tie-grid": 5}
    ):
        raise ValueError(f"Unexpected suite sizes {sizes}")
    x = read("benchmark_means")
    nn = x["NN-base"]
    np.testing.assert_equal(int((x[GP].min(axis=1) > nn).sum()), 7)
    np.testing.assert_equal(int((x[BASELINES].min(axis=1) > nn).sum()), 9)
    np.testing.assert_array_equal(
        x[PRIMARY + ["input only"]].mean().round(3), [0.396, 0.460, 0.475, 0.513, 0.500]
    )
    np.testing.assert_array_equal(read("freesolv").R2.round(2), [0.87, 0.61])
    np.testing.assert_array_equal(
        read("overlap_correlations").r_overlap_gap.round(2), [-0.32, -0.26, -0.62, -0.21]
    )
    grid = read("grid_nauc_scores")
    np.testing.assert_array_equal(grid[GP].gt(grid["NN-base"], axis=0).sum(), [113, 79, 78])
    np.testing.assert_equal(read("grid_polar_ranks").first_case.nunique(), 124)
    np.testing.assert_equal(read("frozen_summary").states.item(), 355)
    np.testing.assert_equal(int(round(read("scaling").crossing.item())), 38)
    if figures:
        from pypdf import PdfReader

        for i in (1, 2, 3, 4, 5, "S1", "S2", "S3"):
            path = out / "figures" / f"fig{i}.pdf"
            doc = PdfReader(path)
            if len(doc.pages) != 1 or not doc.pages[0].get_contents().get_data():
                raise ValueError(f"Missing figure content in {path}")
        print("Checked eight single-page figure PDFs.")
    print(
        f"Matched all {n} rows of Table 1 and Supplementary Tables 1–6, and the numerical checks."
    )
