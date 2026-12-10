"""Figure checks (spec 9). The numbers Figure 1's TikZ panel prints are the ones
scripts/06_figures.py writes from results/, every figure exists as a PDF with a 300-dpi PNG, and
the thumbnail is 1200 x 630. Building the figures needs pdflatex and pdftoppm, so the tests read
the tracked files instead of drawing them again."""

from __future__ import annotations

import importlib.util
import json
import re
from typing import Any

import pytest
from PIL import Image

from avmcp.config import RESULTS_DIR, ROOT

FIG = ROOT / "figures"
FIGURES = (
    "overview",
    "coverage_by_year",
    "validated_vs_all",
    "township_coverage",
    "miss_direction",
    "income_quintile",
)


def _script() -> Any:
    spec = importlib.util.spec_from_file_location("figures_06", ROOT / "scripts" / "06_figures.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(name: str) -> dict[str, Any]:
    path = RESULTS_DIR / name
    if not path.exists():
        pytest.skip(f"results/{name} not written yet")
    return json.loads(path.read_text())


def test_overview_numbers_are_what_the_script_writes_from_results() -> None:
    text = _script().overview_numbers_tex(
        _load("headline.json"), _load("data_2026.json"), _load("point_metrics.json")
    )
    assert (FIG / "overview_numbers.tex").read_text() == text


def test_overview_tikz_takes_its_counts_from_the_macros() -> None:
    """Panel (a) prints counts and settings only through the generated macros, and uses every
    one of them; no thousands-separated count or percentage is typed into the TikZ source."""
    src = (FIG / "overview.tex").read_text()
    assert r"\input{overview_numbers.tex}" in src
    body = re.sub(r"(?<!\\)%.*", "", src[src.index(r"\begin{document}") :])  # drop comments
    assert not re.search(r"\d,\d{3}", body), "a count is typed into overview.tex"
    assert not re.search(r"\d\\%", body), "a percentage is typed into overview.tex"
    defs = (FIG / "overview_numbers.tex").read_text()
    names = re.findall(r"\\newcommand\{\\(\w+)\}", defs)
    assert names
    for name in names:
        assert re.search(rf"\\{name}(?![A-Za-z])", body), f"macro \\{name} is not used"


def test_every_figure_has_a_pdf_and_a_300_dpi_png() -> None:
    for stem in FIGURES:
        assert (FIG / f"{stem}.pdf").exists(), stem
        with Image.open(FIG / f"{stem}.png") as im:
            dpi = im.info.get("dpi")
            assert dpi is not None and round(dpi[0]) == 300 and round(dpi[1]) == 300, stem
    with Image.open(FIG / "overview_thumbnail.png") as im:
        assert im.size == (1200, 630)
    leftovers = [p.name for p in FIG.iterdir() if p.suffix in {".aux", ".log"}]
    assert not leftovers, leftovers
