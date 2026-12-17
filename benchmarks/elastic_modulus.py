"""Build common composition-level shear-modulus pools from three indexed tables."""

import argparse

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from benchmarks import _common

SOURCES = ["chgnet", "sevennet", "mattersim"]


def read_shared():
    columns = {}
    for s in SOURCES:
        f = (
            pd.read_csv(_common.DATA_DIR / "sources" / (s + "_elastic.csv"))
            .set_index("idx", verify_integrity=True)
            .sort_index()
        )
        if len(f) != 10987:
            raise ValueError("Expected a complete set of structure identifiers")
        keep = np.isfinite(f[["dft_G", "mlip_G"]]).all(axis=1) & (f.dft_G > 0) & (f.mlip_G > 0)
        columns[s] = f.loc[keep, ["formula", "dft_G", "mlip_G"]]
    idx = (
        columns["chgnet"]
        .index.intersection(columns["sevennet"].index)
        .intersection(columns["mattersim"].index)
        .sort_values()
    )
    z = columns["chgnet"].loc[idx, ["formula", "dft_G"]].copy()
    for s, f in columns.items():
        g = f.loc[idx]
        if not z.formula.equals(g.formula) or not np.allclose(g.dft_G, z.dft_G, rtol=1e-12):
            raise ValueError("Inconsistent aligned structures")
        z[s] = g.mlip_G
    return z


def features(z):
    from matminer.featurizers.composition import ElementProperty
    from pymatgen.core import Composition

    magpie = ElementProperty.from_preset("magpie")
    magpie.set_n_jobs(1)
    formulas, first, inv = np.unique(z.formula, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    feats = np.asarray(
        magpie.featurize_many([Composition(f) for f in formulas], ignore_errors=False, pbar=False),
        float,
    )
    if not np.isfinite(feats).all():
        raise ValueError("Invalid features")
    # Fit a single unsupervised basis across the shared structures. Transform each composition once.
    base = StandardScaler().fit_transform(feats[inv])
    pca = PCA(n_components=10, svd_solver="full").fit(base)
    x = pca.transform(base[first])
    x = StandardScaler().fit_transform(x[inv])[first]
    assert len(x) == len(np.unique(x, axis=0))
    return formulas, x


def build_all(models=SOURCES):
    z = read_shared()
    formulas, x = features(z)
    groups = z.groupby("formula", sort=True)
    means = groups[["dft_G", *SOURCES]].mean()
    assert np.array_equal(means.index, formulas)
    assert (len(z), len(means), sum(groups.size() > 1)) == (10710, 9495, 784)
    assert means.dft_G.idxmax() == "BeCN2" and np.isclose(means.dft_G.max(), 292.0)
    index = pd.DataFrame(
        {
            "formula": formulas,
            "n_structures": groups.size().values,
            "structure_ids": groups["dft_G"]
            .apply(lambda f: "|".join(str(i) for i in f.index))
            .values,
        }
    )
    index.to_csv(_common.DATA_DIR / "elastic_index.csv", index=False)
    for model in models:
        print(
            _common.write_benchmark_csv(
                "elastic_" + model + "_shear", x, -means.dft_G.values, -means[model].values
            )
        )


def build(model):
    build_all([model])
    return _common.DATA_DIR / ("elastic_" + model + "_shear.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=SOURCES, default=SOURCES)
    build_all(ap.parse_args().models)
