"""One shared matplotlib style for every figure.

Text is typeset by pdflatex through matplotlib's PGF backend with the font lines of
figures/overview.tex (helvet scaled to 0.95 as the sans-serif default, plus sans-serif math), so
the panels placed in Figure 1 and the result plots use the same font as the TikZ panel. Sizes
follow it too: 9 pt (TikZ's \\small) for axis labels and titles, 7 pt (\\scriptsize) for ticks,
legends and notes, never smaller. Every figure is saved as a PDF and rasterised to a 300-dpi PNG
with pdftoppm (poppler), so the PNG shows exactly what the PDF holds.

Colours: methods that appear in several figures keep one colour everywhere. They use the first
three slots of a categorical palette that passes colour-blind separation checks on every pair
(blue, orange, aqua); SCP-A and SCP-B share blue (solid vs dashed, one family), and the other
methods are grey with direct labels. Orange and aqua sit below 3:1 contrast on white, so every
coloured series also carries a legend entry or a direct label. Red text (FINDING) marks at most
one key result per panel, as in the TikZ style guide.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("pgf")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

CM = 1 / 2.54  # inches per centimetre
DPI = 300

PREAMBLE = (
    r"\usepackage[scaled=0.95]{helvet}"
    r"\renewcommand{\familydefault}{\sfdefault}"
    r"\usepackage{sansmath}\sansmath"
)

# Text and frame colours of figures/overview.tex (its preamble)
INK = "#1F2937"
INK_SOFT = "#4B5563"
GRID = "#E5E7EB"
GREY = "#6B7280"
GREY_LIGHT = "#D1D5DB"
FINDING = "#B03A2E"  # red, for the one key result of a panel

# Categorical slots (validated: worst all-pairs CVD delta E 12.6, normal-vision 23.0)
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"

METHOD_STYLE: dict[str, dict[str, Any]] = {
    "scp_a": {"color": BLUE, "ls": "-", "marker": "o", "filled": True},
    "scp_b": {"color": BLUE, "ls": (0, (4, 2)), "marker": "o", "filled": False},
    "mcp_dec": {"color": ORANGE, "ls": "-", "marker": "s", "filled": True},
    "cqr_b": {"color": AQUA, "ls": "-", "marker": "D", "filled": True},
    "aci_dec": {"color": GREY, "ls": "-", "marker": "^", "filled": True},
    "tcp": {"color": GREY, "ls": "-", "marker": "v", "filled": True},
    "ncp_b": {"color": GREY, "ls": "-", "marker": "P", "filled": True},
    "mcqr_dec": {"color": GREY, "ls": "-", "marker": "X", "filled": True},
}

# Miss direction (a diverging pair with a neutral middle): below the interval = the model
# over-valued the home, above = it under-valued it.
BELOW = ORANGE
INSIDE = "#E5E7EB"
ABOVE = BLUE

SMALL = 9  # pt, TikZ \small
TINY = 7  # pt, TikZ \scriptsize: the smallest size used


def use_style() -> None:
    """Set the shared rcParams (call once before building figures)."""
    plt.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": PREAMBLE,
            "text.usetex": False,
            "font.family": "sans-serif",
            "font.size": SMALL,
            "axes.titlesize": SMALL,
            "axes.labelsize": SMALL,
            "xtick.labelsize": TINY,
            "ytick.labelsize": TINY,
            "legend.fontsize": TINY,
            "legend.frameon": False,
            "legend.handlelength": 2.2,
            "legend.borderaxespad": 0.2,
            "axes.edgecolor": INK_SOFT,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.6,
            "patch.linewidth": 0.5,
            "figure.dpi": 100,
            "savefig.dpi": DPI,
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.02,
            "figure.constrained_layout.w_pad": 0.02,
        }
    )


def tex(text: str) -> str:
    """Escape the characters LaTeX treats specially in plain text (the PGF backend passes text
    to pdflatex as is)."""
    for ch in ("%", "&", "#"):
        text = text.replace(ch, "\\" + ch)
    return text


def pct_formatter(decimals: int = 0) -> FuncFormatter:
    """Tick labels for shares: 0.9 -> 90%."""
    return FuncFormatter(lambda x, _pos: f"{100 * x:.{decimals}f}\\%")


def nominal_line(ax, y: float, label: str | None = None, x: float | None = None, **kw) -> None:
    """A dashed reference line (the nominal level or a threshold), with an optional label at its
    right end."""
    ax.axhline(y, color=kw.pop("color", INK_SOFT), lw=0.8, ls=(0, (4, 3)), zorder=1.5)
    if label:
        xmax = ax.get_xlim()[1] if x is None else x
        ax.text(
            xmax,
            y,
            label,
            ha="right",
            va="bottom",
            fontsize=TINY,
            color=INK_SOFT,
            **kw,
        )


def method_line_kw(method: str) -> dict[str, Any]:
    st = METHOD_STYLE[method]
    return {
        "color": st["color"],
        "ls": st["ls"],
        "marker": st["marker"],
        "markerfacecolor": st["color"] if st["filled"] else "white",
        "markeredgecolor": st["color"],
        "markeredgewidth": 0.9,
    }


def pdftoppm() -> str:
    exe = shutil.which("pdftoppm")
    if exe is None:
        raise SystemExit("pdftoppm (poppler) is needed to rasterise the figures; install poppler")
    return exe


def rasterise(pdf: Path, dpi: int = DPI) -> Path:
    """PNG of a one-page PDF at `dpi` (pdftoppm), next to it."""
    stem = pdf.with_suffix("")
    subprocess.run(
        [pdftoppm(), "-png", "-r", str(dpi), "-singlefile", str(pdf), str(stem)],
        check=True,
        capture_output=True,
    )
    return stem.with_suffix(".png")


def save(fig, stem: Path, png: bool = True) -> list[Path]:
    """Save `fig` as stem.pdf (fixed size, no metadata dates) and, by default, a 300-dpi PNG."""
    pdf = stem.with_suffix(".pdf")
    fig.savefig(pdf, backend="pgf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    out = [pdf]
    if png:
        out.append(rasterise(pdf))
    return out
