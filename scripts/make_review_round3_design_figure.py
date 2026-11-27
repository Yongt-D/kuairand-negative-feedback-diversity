"""Compile publication-grade TikZ figures used in the round-3 manuscript."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "figures"
TIKZ_DIR = FIGURE_DIR / "tikz"

SOURCES = (
    "figure0_round3_design_overview_tikz.tex",
    "figure3_round3_diversity_profile_tikz.tex",
)


def compile_tikz(source: Path) -> Path:
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        raise RuntimeError("pdflatex was not found on PATH")
    subprocess.run(
        [
            pdflatex,
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={FIGURE_DIR.as_posix()}",
            source.as_posix(),
        ],
        cwd=ROOT,
        check=True,
    )
    output = FIGURE_DIR / f"{source.stem}.pdf"
    if not output.exists():
        raise RuntimeError(f"Expected output was not created: {output}")
    return output


def main() -> None:
    outputs = [compile_tikz(TIKZ_DIR / name) for name in SOURCES]

    # Keep the stable manuscript filename for the design overview.
    stable_design = FIGURE_DIR / "figure0_round3_design_overview.pdf"
    shutil.copy2(outputs[0], stable_design)

    for source in SOURCES:
        stem = Path(source).stem
        for suffix in (".aux", ".log"):
            intermediate = FIGURE_DIR / f"{stem}{suffix}"
            if intermediate.exists():
                intermediate.unlink()

    print(stable_design)
    print(outputs[1])


if __name__ == "__main__":
    main()
