"""Every number in README.md traces to a key in results/*.json.

scripts/make_report.py builds the README with every number handed out by a Trace, which records
the results file, the key and the formatter of each one and wraps the value in a marker. These
tests rebuild the README and check that it equals the tracked file, re-read every traced value
from its key with this file's own lookup and check that it formats to the text shown, and check
that nothing else in the README, the hand-written sections included, is a number, apart from a
short list of names (H1-H4, R1-R12, script names, section numbers). Runs on a fresh clone (no
data/).
"""

from __future__ import annotations

import importlib.util
import json
import re
from types import ModuleType
from typing import Any

import pytest

from avmcp.config import RESULTS_DIR, ROOT

README = ROOT / "README.md"

# Digits allowed outside traced values: names of things, not results.
NAMES = (
    r"\bH[1-4]\b",  # the hypotheses
    r"\bR(?:1[0-2]|[1-9])\b",  # the robustness checks
    r"\bFigure 1\b",
    r"\b0[1-7]_[a-z_]+\.py\b",  # the pipeline scripts
    r"\bsection \d+\b",  # a section of DATA.md
    r"https://jinnn11\.github\.io/cook-county-avm-conformal/",  # the live demo
    r"github\.com/jinnn11/cook-county-avm-conformal",  # the repository
)
# The README's sections, in order: Figure 1, the headings, and the folded sections by their
# <summary> line.
SECTIONS = (
    "[![Figure 1:",
    "## What I found",
    "## How it works",
    "<summary>Data:",
    "<summary>Point model:",
    "<summary>Interval methods:",
    "<summary>Evaluation:",
    "## Run it",
    "<summary>Every step,",
    "<summary>Demo:",
    "<summary>Repository map and tests",
    "## Results in more detail",
    "<summary>Headline results:",
    "### H1,",
    "### H2,",
    "### H3,",
    "### H4,",
    "<summary>Robustness checks:",
    "<summary>Limitations",
    "<summary>Why it matters",
    "## Design decisions",
    "## Data and license",
    "## Author",
)
# Wording the decision log rules out (decisions 94 and 97) and claims the project never makes.
FORBIDDEN = (
    "because the model anchors",
    "anchoring explains",
    "explained by anchoring",
    "shrinks calibration residuals",
    "too narrow",
    "the first to",
    "first study",
    "novel",
)


def value(data: Any, path: str) -> Any:
    """The value at a '/'-separated path: '*' maps over a list or a dict's values, '#keys' takes
    a dict's keys, digits index a list."""
    if not path:
        return data
    head, _, rest = path.partition("/")
    if head == "*":
        items = data if isinstance(data, list) else list(data.values())
        return [value(x, rest) for x in items]
    if head == "#keys":
        return value(list(data), rest)
    return value(data[int(head)] if isinstance(data, list) else data[head], rest)


def generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_report", ROOT / "scripts" / "make_report.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built() -> tuple[ModuleType, str, Any]:
    if not (RESULTS_DIR / "headline.json").exists():
        pytest.skip("results/headline.json not written yet")
    mod = generator()
    marked, trace = mod.readme_marked(mod.readme_kept(README.read_text()))
    return mod, marked, trace


def test_readme_is_what_the_generator_writes(built) -> None:
    mod, marked, _ = built
    assert README.read_text() == mod.unmark(marked), "README.md is stale: run `make report`"


def test_every_traced_value_reads_back_from_its_results_key(built) -> None:
    mod, marked, trace = built
    spans = mod.MARKED.findall(marked)
    # Every value the generator read is shown (some twice).
    assert {int(i) for i, _ in spans} == set(range(len(trace.keys)))
    files: dict[str, Any] = {}
    numbers = 0
    for i, text in spans:
        file, path, fmt = trace.keys[int(i)]
        if file not in files:
            files[file] = json.loads((RESULTS_DIR / file).read_text())
        assert mod.FORMATS[fmt](value(files[file], path)) == text, (file, path, fmt, text)
        numbers += bool(re.search(r"\d", text))
    assert numbers > 200


def test_nothing_else_in_the_readme_is_a_number(built) -> None:
    mod, marked, _ = built
    rest = mod.MARKED.sub(" ", marked)
    for pattern in NAMES:
        rest = re.sub(pattern, " ", rest)
    untraced = [line for line in rest.splitlines() if re.search(r"\d", line)]
    assert not untraced, untraced[:5]


def test_readme_follows_the_outline_and_its_links_resolve() -> None:
    text = README.read_text()
    at = [text.find("\n" + s) for s in SECTIONS]
    assert all(i >= 0 for i in at), [s for s, i in zip(SECTIONS, at, strict=True) if i < 0]
    assert at == sorted(at)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith(("http://", "https://", "#")):
            continue
        assert (ROOT / target).exists(), target
    anchors = re.findall(r"\]\(#([^)]+)\)", text)
    headings = {
        re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-")
        for h in re.findall(r"^#+ (.+)$", text, re.MULTILINE)
    }
    assert set(anchors) <= headings, set(anchors) - headings


def test_readme_avoids_ruled_out_wording() -> None:
    text = README.read_text().lower()
    assert not [w for w in FORBIDDEN if w in text]
    assert "partly anchors" in text  # decision 94
