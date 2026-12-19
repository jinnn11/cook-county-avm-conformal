"""The static demo in docs/, checked without a browser.

- docs/app.js and the Node runner parse (`node --check`);
- every file the page loads exists: the scripts and style sheet in index.html, the vendored chart
  library (checked against the SHA-256 of its official release in docs/vendor/README.md) and the
  data files app.js fetches, which must parse as JSON;
- for three sample selections in each tab, what the page would show (app.js's view functions run
  in Node by tests/demo_views.js) equals a Python recomputation from results/ and the data files:
  every displayed number and every formatted string;
- the page carries its footer (no records, data credit, not a valuation).

Node is needed for the view checks; they are skipped where it is missing.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
from decimal import ROUND_HALF_UP, Decimal
from html.parser import HTMLParser
from typing import Any

import pytest

from avmcp.config import RESULTS_DIR, ROOT

DOCS = ROOT / "docs"
NODE = shutil.which("node")
FOOTER = (
    "Aggregates and synthetic profiles only; no individual sale records. Data: Cook County "
    "Assessor's Office. Not an official valuation."
)
SELECTIONS = {
    "coverage": [
        {"method": "scp_a", "period": "pooled", "grouping": "decile"},
        {"method": "mcp_dec", "period": "2023", "grouping": "township"},
        {"method": "aci_dec", "period": "2025", "grouping": "income"},
    ],
    "profiles": [
        {"township": "10", "size": "typical", "age": "typical"},
        {"township": "77", "size": "smaller", "age": "older"},
        {"township": "38", "size": "larger", "age": "newer"},
    ],
}
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _load(path) -> dict[str, Any]:
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} not written yet")
    return json.loads(path.read_text())


# JavaScript's Number.prototype.toFixed and Math.round on the exact binary value (ties go up; every
# number formatted here is positive), so the Python side formats exactly like the page.
def to_fixed(x: float, digits: int) -> str:
    return str(Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def fmt_pct(x: float, digits: int = 1) -> str:
    return to_fixed(100 * x, digits) + "%"


def fmt_int(n: float) -> str:
    return f"{int(Decimal(n).quantize(Decimal(1), rounding=ROUND_HALF_UP)):,}"


def fmt_dollars(x: float) -> str:
    return "$" + fmt_int(int(Decimal(x / 1000).quantize(Decimal(1), rounding=ROUND_HALF_UP)) * 1000)


class _Refs(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        for key in ("src", "href"):
            v = a.get(key)
            if v and not re.match(r"^[a-z]+:|^#", v):
                self.refs.append(v)


def _views() -> dict[str, Any]:
    out = subprocess.run(
        [NODE, str(ROOT / "tests" / "demo_views.js"), json.dumps(SELECTIONS)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return json.loads(out.stdout)


@needs_node
def test_scripts_parse() -> None:
    for path in (DOCS / "app.js", ROOT / "tests" / "demo_views.js"):
        subprocess.run([NODE, "--check", str(path)], check=True, capture_output=True, timeout=60)


def test_page_references_exist_and_vendored_library_is_the_release() -> None:
    html = (DOCS / "index.html").read_text()
    parser = _Refs()
    parser.feed(html)
    assert {"style.css", "app.js", "vendor/chart.umd.min.js"} <= set(parser.refs)
    for ref in parser.refs:
        assert (DOCS / ref).is_file(), ref
    sums = re.findall(r"^([0-9a-f]{64})  (\S+)$", (DOCS / "vendor" / "README.md").read_text(), re.M)
    assert {name for _, name in sums} == {"chart.umd.min.js", "LICENSE-chartjs.md"}
    for digest, name in sums:
        assert hashlib.sha256((DOCS / "vendor" / name).read_bytes()).hexdigest() == digest, name
    assert FOOTER in " ".join(html.split())


@needs_node
def test_every_fetched_file_exists_and_parses() -> None:
    files = _views()["files"]
    assert set(files) == {"coverage", "profiles"}
    for rel in files.values():
        path = DOCS / rel
        assert path.is_file(), rel
        json.loads(path.read_text())


def _coverage_expected(cov: dict, grid: dict, names: dict, sel: dict) -> dict[str, Any]:
    """Tab 1 recomputed from results/coverage_grid.json (the cells) and coverage.json (labels)."""
    min_n, target = cov["min_n"], 1 - cov["alpha"]
    src = grid["methods"][sel["method"]]["validated"][sel["grouping"]][sel["period"]]
    kept = [c for c in src if c["n"] >= min_n]
    hidden = sum(1 for c in src if 0 < c["n"] < min_n)
    shown = cov["cells"][sel["method"]][sel["period"]][sel["grouping"]]["rows"]
    if sel["grouping"] == "township":  # the page lists townships by name
        kept.sort(key=lambda c: names[c["group"]])
    assert len(shown) == len(kept)
    rows = []
    for c, label in zip(kept, (r["group"] for r in shown), strict=True):
        if sel["grouping"] == "township":
            assert label == names[c["group"]]
        lo, hi = c["coverage_ci"]
        rows.append(
            {
                "group": label,
                "n": c["n"],
                "coverage": c["coverage"],
                "lo": lo,
                "hi": hi,
                "below": c["below"],
                "above": c["above"],
                "width": c["median_rel_width"],
                "text": {
                    "n": fmt_int(c["n"]),
                    "coverage": fmt_pct(c["coverage"]),
                    "ci": f"[{fmt_pct(lo)}, {fmt_pct(hi)}]",
                    "below": fmt_pct(c["below"]),
                    "above": fmt_pct(c["above"]),
                    "width": fmt_pct(c["median_rel_width"], 0),
                },
            }
        )
    short = sum(r["hi"] < target for r in rows)
    summary = f"{len(rows)} groups shown"
    if hidden:
        summary += f", {hidden} hidden (fewer than {fmt_int(min_n)} test sales)"
    summary += (
        f". {short} of {len(rows)} are below the {fmt_pct(target, 0)} target even at the upper "
        "end of their 95% interval."
    )
    return {
        "rows": rows,
        "hidden": hidden,
        "target": target,
        "belowTarget": short,
        "summary": summary,
    }


@needs_node
def test_coverage_tab_matches_a_recomputation_from_results() -> None:
    cov = _load(DOCS / "data" / "coverage.json")
    grid = _load(RESULTS_DIR / "coverage_grid.json")
    names = _load(RESULTS_DIR / "secondary.json")["township_names"]
    got = _views()["coverage"]
    for sel, view in zip(SELECTIONS["coverage"], got, strict=True):
        want = _coverage_expected(cov, grid, names, sel)
        assert view == want, sel
    assert any(v["hidden"] for v in got)  # the selections exercise the 300-sale rule


def _interval(rule: str, centre: float, pred: dict, cal: dict, decile: int) -> tuple[float, float]:
    """scripts/03_intervals.py's construction for one home, in log price."""
    qlo, qhi = min(pred["q05"], pred["q95"]), max(pred["q05"], pred["q95"])
    if rule == "symmetric":
        return centre - cal["q"], centre + cal["q"]
    if rule == "normalized":
        return centre - cal["q"] * pred["sigma"], centre + cal["q"] * pred["sigma"]
    if rule == "cqr":
        return qlo - cal["q"], qhi + cal["q"]
    q = cal["q_by_decile"][decile - 1]
    if rule == "by_decile":
        return centre - q, centre + q
    assert rule == "cqr_by_decile"
    return qlo - q, qhi + q


def test_profile_calibration_is_the_2025_calibration_in_results() -> None:
    prof = _load(DOCS / "data" / "profiles.json")
    iv = _load(RESULTS_DIR / "intervals.json")["origins"][str(prof["origin"])]
    month = int(prof["valuation_date"][5:7])
    expected_rule = {
        "scp_a": ("symmetric", "a"),
        "scp_b": ("symmetric", "b"),
        "tcp": ("symmetric", "a"),
        "ncp_b": ("normalized", "b"),
        "cqr_b": ("cqr", "b"),
        "mcp_dec": ("by_decile", "b"),
        "aci_dec": ("by_decile", "b"),
        "mcqr_dec": ("cqr_by_decile", "b"),
    }
    assert [m["key"] for m in prof["methods"]] == list(iv["methods"])
    for m in prof["methods"]:
        assert (m["rule"], m["centre"]) == expected_rule[m["key"]]
        cal, src = prof["calibration"][m["key"]], iv["methods"][m["key"]]
        if m["key"] == "aci_dec":
            paths = sorted(src["paths"], key=lambda p: p["decile"])
            assert cal["q_by_decile"] == [p["q"][month - 1] for p in paths]
        elif "q_by_decile" in src:
            assert cal["q_by_decile"] == src["q_by_decile"]
        else:
            assert cal["q"] == src["q"]
    assert prof["decile_cuts_log"] == iv["decile_cuts_log"]
    cuts = prof["decile_cuts_log"]
    for p in prof["profiles"]:  # deciles follow the cut points (a cut point goes up)
        assert p["decile"] == 1 + sum(p["pred"]["b"] >= c for c in cuts)


@needs_node
def test_profile_tab_matches_a_recomputation() -> None:
    prof = _load(DOCS / "data" / "profiles.json")
    got = _views()["profiles"]
    for sel, view in zip(SELECTIONS["profiles"], got, strict=True):
        (p,) = [
            r
            for r in prof["profiles"]
            if (r["township"], r["size"], r["age"]) == (sel["township"], sel["size"], sel["age"])
        ]
        assert view["decile"] == p["decile"]
        assert view["bldgSf"] == p["bldg_sf"] and view["yearBuilt"] == p["year_built"]
        assert math.isclose(view["pointA"], math.exp(p["pred"]["a"]), rel_tol=1e-12)
        assert math.isclose(view["pointB"], math.exp(p["pred"]["b"]), rel_tol=1e-12)
        assert view["text"] == {
            "bldgSf": f"{fmt_int(p['bldg_sf'])} sq ft",
            "yearBuilt": str(p["year_built"]),
            "pointA": fmt_dollars(math.exp(p["pred"]["a"])),
            "pointB": fmt_dollars(math.exp(p["pred"]["b"])),
        }
        assert [r["key"] for r in view["rows"]] == [m["key"] for m in prof["methods"]]
        for m, row in zip(prof["methods"], view["rows"], strict=True):
            centre_log = p["pred"][m["centre"]]
            lo, hi = _interval(
                m["rule"], centre_log, p["pred"], prof["calibration"][m["key"]], p["decile"]
            )
            lower, upper, centre = math.exp(lo), math.exp(hi), math.exp(centre_log)
            assert lower < upper
            assert math.isclose(row["lower"], lower, rel_tol=1e-12), m["key"]
            assert math.isclose(row["upper"], upper, rel_tol=1e-12), m["key"]
            assert math.isclose(row["centre"], centre, rel_tol=1e-12), m["key"]
            assert row["text"] == {
                "lower": fmt_dollars(lower),
                "upper": fmt_dollars(upper),
                "width": fmt_pct((upper - lower) / centre, 0),
            }, m["key"]


def test_python_formatting_matches_javascript_rules() -> None:
    assert fmt_pct(0.60682) == "60.7%"
    assert to_fixed(0.125, 2) == "0.13"  # JS rounds an exact tie up; Python's format would not
    assert to_fixed(1.005, 2) == "1.00"  # 1.005 is just below the tie in binary, as in JS
    assert fmt_dollars(615_499.0) == "$615,000" and fmt_dollars(615_500.0) == "$616,000"
    assert fmt_int(1234567) == "1,234,567"


def test_hidden_group_minimum_is_the_worst_group_minimum_of_results() -> None:
    """The README cites the demo's minimum from results/coverage_grid.json; keep them equal."""
    cov = _load(DOCS / "data" / "coverage.json")
    grid = _load(RESULTS_DIR / "coverage_grid.json")
    assert cov["min_n"] == grid["min_group_for_worst"] == 300
