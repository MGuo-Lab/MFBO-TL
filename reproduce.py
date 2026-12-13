"""Recreate the nAUC results and figures from the supplied search records."""

import argparse
import importlib
from pathlib import Path

from study import analyse, records
from study.metrics import ROOT


def plot(out):
    import matplotlib as mpl

    mpl.use("Agg")
    for group in ("figure", "supp"):
        for i in range(1, 6):
            with mpl.rc_context():
                module = importlib.import_module(f"study.plots.{group}{i}")
                module.draw(out)
    print(f"Wrote five main and five supplementary figures in {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "study")
    p.add_argument("--tables-only", action="store_true", help="Skip the ten PDF figures")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Also check costs and replay all recorded candidate indices",
    )
    args = p.parse_args()
    if args.verify:
        records.verify()
    analyse.main(args.out)
    if not args.tables_only:
        plot(args.out)


if __name__ == "__main__":
    main()
