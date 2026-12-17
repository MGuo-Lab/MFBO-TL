"""Make each diagram in an isolated matplotlib process with its own style."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .records import ROOT

SOURCES = ROOT / "figures"


def render(out, tex=False):
    target = out / "figures"
    target.mkdir(exist_ok=True)
    if tex:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            shutil.copyfile(SOURCES / "overview.tex", work / "overview.tex")
            (work / "fig1.tex").write_text(r"""\documentclass[border=0pt]{standalone}
\usepackage{graphicx}
\begin{document}
\includegraphics[width=7.2in]{overview.pdf}
\end{document}
""")
            for file in ("overview.tex", "fig1.tex"):
                subprocess.run([os.getenv("TECTONIC", "tectonic"), file], cwd=work, check=True)
            shutil.copyfile(work / "fig1.pdf", target / "fig1.pdf")
    else:
        shutil.copyfile(SOURCES / "fig1.pdf", target / "fig1.pdf")
    for id_ in ("2", "3", "4", "5", "S1", "S2", "S3"):
        subprocess.run(
            [sys.executable, str(SOURCES / f"fig{id_}.py"), str(out)],
            check=True,
            env=dict(os.environ, MPLBACKEND="Agg"),
        )
    print("Figures 1–5 and S1–S3:", target)
