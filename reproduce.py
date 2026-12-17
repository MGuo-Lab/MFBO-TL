"""Rebuild the reported results offline using recorded candidate selections."""

import argparse
import os
from pathlib import Path

for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "1"
from study.analysis import benchmarks, pool_table
from study.diagnostics import profiles, ranking, shear
from study.records import ROOT, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "outputs", help="Directory for generated results"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Also compare against the manuscript and archived input digests",
    )
    parser.add_argument(
        "--tex", action="store_true", help="Rebuild the Fig. 1 schematic using Tectonic"
    )
    parser.add_argument("--no-figures", action="store_true", help="Skip rendering the vector PDFs")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if args.verify:
        from study.verify import inputs

        inputs()
    data, curves, matches = replay(out)
    pool_table(out)
    benchmarks(data, curves, out)
    ranking(data, out)
    shear(out)
    profiles(out)
    if not args.no_figures:
        from study.render import render

        render(out, args.tex)
    if args.verify:
        from study.verify import check

        check(out, matches, not args.no_figures)
    print("Results written to", out)


if __name__ == "__main__":
    main()
