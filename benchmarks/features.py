"""Reconstruct the standardised model inputs and the FreeSolv subset from CSV."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.preprocessing import StandardScaler

from study.records import DATA, POOLS, ROOT

from ._common import smiles_to_rdkit_pca


def alkane(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return (
        len(Chem.GetMolFrags(mol)) == 1
        and mol.GetRingInfo().NumRings() == 0
        and all(a.GetAtomicNum() in (1, 6) and not a.GetFormalCharge() for a in mol.GetAtoms())
        and all(b.GetBondType() == Chem.BondType.SINGLE for b in mol.GetBonds())
    )


def rebuild(out):
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, config in list(POOLS.items()) + [("grid", ("polarizability_pca10",))]:
        df = pd.read_csv(DATA / (config[0] + ".csv"))
        if name == "FreeSolv":
            subset = df.loc[df.smiles.map(alkane), ["smiles"]]
            ref = pd.read_csv(DATA / "alkanes.csv", index_col="row_index")
            pd.testing.assert_frame_equal(subset.rename_axis("row_index"), ref)
            subset.to_csv(out / "alkanes.csv", index_label="row_index")
        if "smiles" in df:
            vals = smiles_to_rdkit_pca(df.smiles, random_state=42)
        else:
            vals = df.drop(columns=["HF", "LF"]).to_numpy()
        arrays[name] = StandardScaler().fit_transform(vals)
    np.savez_compressed(out / "features.npz", **arrays)
    with np.load(DATA / "features.npz") as ref:
        for name, vals in arrays.items():
            print(name, vals.shape, "maximum absolute difference", abs(vals - ref[name]).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "inputs")
    rebuild(parser.parse_args().out)
