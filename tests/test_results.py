"""The tracked results agree with the registered rules and with each other: every decision in
results/headline.json follows from its own numbers, the leave-one-year-out choices reproduce, the
reported CI is the coarse one exactly where the rule says so, numbers shared between files match,
and the robustness summaries repeat each check's own reading. Runs on a fresh clone (no data/)."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from typing import Any

import pytest

from avmcp import readouts as R
from avmcp.config import RESULTS_DIR, ROOT, load_config

HEADLINE = RESULTS_DIR / "headline.json"


def load(name: str) -> dict[str, Any]:
    path = RESULTS_DIR / name
    if not path.exists():
        pytest.skip(f"results/{name} not written yet")
    return json.loads(path.read_text())


def walk(obj: Any) -> Iterator[dict[str, Any]]:
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


def test_reported_ci_is_the_coarse_one_exactly_where_it_is_much_wider() -> None:
    h = load("headline.json")
    widening = float(load_config()["decision_rules"]["block_ci_material_widening"])
    seen = 0
    for d in walk(h):
        if "ci_nbhd_month" not in d:
            continue
        seen += 1
        if "ci_nbhd_year" not in d:
            assert d["ci"] == d["ci_nbhd_month"]
            continue
        ratio = d["width_ratio_nbhd_year"]  # None: a collapsed primary interval (infinite ratio)
        wide = ratio is None or ratio > 1 + widening
        assert d["ci"] == (d["ci_nbhd_year"] if wide else d["ci_nbhd_month"])
        assert d["ci_source"] == ("nbhd_year" if wide else "nbhd_month")
    assert seen > 10


def test_every_h1_to_h4_number_carries_both_block_intervals() -> None:
    """PREREGISTRATION.md section 6: the neighbourhood x year check covers every H1-H4 readout,
    pooled and by year (fix3: the yearly values and the leave-one-year-out cells too)."""
    h = load("headline.json")
    seen = yearly = 0
    for key in ("H1", "H2", "H3", "H4"):
        for d in walk(h[key]):
            if "estimate" in d and "ci" in d:
                seen += 1
                assert "ci_nbhd_year" in d and "ci_nbhd_month" in d, d
        for d in walk(h[key]):
            for p, rec in d.get("yearly", {}).items():
                yearly += 1
                assert "ci_nbhd_year" in rec, (key, p)
    assert seen > 100 and yearly >= 20
    for rec in h["H2"]["leave_one_year_out"]:
        assert "ci_nbhd_year" in rec["held_out_worst_decile"]
    for p in map(str, h["test_years"]):
        for scope in ("bottom_decile", "overall"):
            assert "ci_nbhd_year" in h["H3"]["methods"]["scp_a"][scope]["yearly_change"][p]
        rec = h["H4"]["scp_a"]["by_definition"]["validated_sale_in_window"][p]
        assert "ci_nbhd_year" in rec["above_contrast_repeat_minus_other"]


def test_h1_decision_follows_its_numbers() -> None:
    h1 = load("headline.json")["H1"]
    a = h1["scp_a"]
    assert h1["decision"] == R.h1_decision(
        a["bottom_decile"]["estimate"], a["gap_top_minus_bottom"]["ci"], h1["threshold"]
    )
    d = h1["decomposition"]["bottom_decile_pooled"]
    nominal = h1["decomposition"]["nominal"]
    assert d["shortfall"]["estimate"] == pytest.approx(
        nominal - d["next_year"]["estimate"], abs=2e-6
    )
    parts = d["market_movement"]["estimate"] + d["tier_heteroscedasticity"]["estimate"]
    assert parts == pytest.approx(d["shortfall"]["estimate"], abs=3e-6)


def test_h2_winner_and_leave_one_year_out_reproduce() -> None:
    h2 = load("headline.json")["H2"]
    cands = [
        {
            "method": c["method"],
            "worst": c["worst_decile_year"]["estimate"],
            "width": c["median_rel_width"],
        }
        for c in h2["candidates"]
    ]
    win = R.h2_select(cands, h2["threshold"])
    assert h2["winner"] == (win["method"] if win else None)
    assert h2["decision"] == ("a method qualifies" if win else "no method qualifies")
    assert h2["best_tier_aware_method"] == (win["method"] if win else "mcp_dec")
    for c in h2["candidates"]:
        assert c["qualifies"] == (c["worst_decile_year"]["estimate"] >= h2["threshold"])
    assert [r["held_out"] for r in h2["leave_one_year_out"]] == load_config()["protocol"][
        "test_years"
    ]
    for rec in h2["leave_one_year_out"]:
        other = rec["candidates_on_other_years"]
        w = R.h2_select(other, h2["threshold"])
        assert rec["chosen"] == (w or R.h2_fallback(other))["method"]
        assert rec["qualified_on_other_years"] == (w is not None)


def test_h3_and_h4_decisions_follow_their_numbers() -> None:
    h = load("headline.json")
    for rec in h["H3"]["methods"].values():
        for scope in ("bottom_decile", "overall"):
            assert rec[scope]["framing"] == R.h3_framing(rec[scope]["change"]["ci"])
            ch = rec[scope]["all"]["estimate"] - rec[scope]["validated"]["estimate"]
            assert rec[scope]["change"]["estimate"] == pytest.approx(ch, abs=2e-6)
    h4 = h["H4"]
    for m in ("scp_a", "cqr_b"):
        assert h4[m]["replicates"] == R.h4_decision(h4[m]["primary_contrast"]["ci"])
    mc = h4["memorization_check"]
    assert mc["decision"] == R.memorization_decision(
        mc["bottom_decile"]["above_difference_fitting_minus_calibration"]["ci"], mc["margin"]
    )


def test_numbers_shared_between_files_match() -> None:
    h = load("headline.json")
    b = load("bootstrap_ci.json")
    first = load("coverage_first.json")["methods"]
    for m, rec in b["methods"].items():
        pooled = rec["validated"]["pooled"]
        assert pooled["overall"]["estimate"] == pytest.approx(
            first[m]["summary"]["overall"], abs=1e-6
        )
    a = b["methods"]["scp_a"]["validated"]["pooled"]
    assert h["H1"]["scp_a"]["bottom_decile"]["estimate"] == a["bottom_decile"]["estimate"]
    assert h["H1"]["scp_a"]["bottom_decile"]["ci_nbhd_month"] == a["bottom_decile"]["ci"]
    r1 = load("robustness/R1.json")["methods"]["scp_a"]["h3"]["pooled"]["bottom_decile"]
    assert (
        r1["change_all"]["estimate"]
        == h["H3"]["methods"]["scp_a"]["bottom_decile"]["change"]["estimate"]
    )


def test_robustness_summary_repeats_each_check() -> None:
    s = load("robustness/summary.json")
    for key, rec in s["conclusions"].items():
        for cid, holds in rec["by_check"].items():
            assert load(f"robustness/{cid}.json")["conclusions"][key]["holds"] == holds
        if rec["by_check"]:
            assert rec["holds_under_every_check_that_tests_it"] == all(rec["by_check"].values())
    r3 = load("robustness/R3.json")["registered_rule"]
    assert r3["full_gap_below_half_of_basic"] == (
        r3["full_model_gap"] < 0.5 * r3["basic_model_gap"]
    )
    material = float(load_config()["decision_rules"]["r11_material_change"])
    for v in load("robustness/R11.json")["registered_rule"]["by_method"].values():
        moved = abs(v["overall_change"]) > material or abs(v["bottom_decile_change"]) > material
        assert v["moves_more_than_1_point"] == moved


def test_optional_summary_repeats_each_optional_check() -> None:
    """robustness/summary_optional.json (ROBUST=all) repeats R6, R9 and R10's own readings; R6
    holds only when it holds under every seed; its memorization readings repeat R6.json."""
    if not (RESULTS_DIR / "robustness" / "summary_optional.json").exists():
        pytest.skip("the optional checks were not run (ROBUST=all)")
    s = load("robustness/summary_optional.json")
    assert set(s["order_run"]) == {"R6", "R9", "R10"}
    for key, rec in s["conclusions"].items():
        for cid, holds in rec["by_check"].items():
            assert load(f"robustness/{cid}.json")["conclusions"][key]["holds"] == holds
        assert rec["primary"] == load("robustness/summary.json")["conclusions"][key]["primary"]
    r6 = load("robustness/R6.json")
    for key, rec in r6["conclusions"].items():
        per = {k: v["conclusions"][key]["holds"] for k, v in r6["seeds"].items()}
        assert rec["by_seed"] == per and rec["holds"] == all(per.values())
    margin = float(load_config()["decision_rules"]["h4_equivalence_margin"])
    assert s["primary_memorization_decision"] == r6["primary_memorization_check"]["decision"]
    for o in s["other_readings"]:
        seed = o["conclusion"].rsplit(" ", 1)[1]
        m = r6["seeds"][seed]["memorization_check"]
        ci = m["bottom_decile"]["above_difference_fitting_minus_calibration"]["ci"]
        assert o["decision"] == m["decision"] == R.memorization_decision(ci, margin)
        assert o["holds"] == (o["decision"] == s["primary_memorization_decision"])
    for m, keys in r6["spread_over_splits"].items():
        for key, rec in keys.items():
            vals = [rec["primary"], *rec["seeds"]]
            assert rec["min"] == min(vals) and rec["max"] == max(vals)
            assert rec["seeds"] == [
                v["methods"][m]["pooled"][key]["estimate"] for v in r6["seeds"].values()
            ]


def test_results_md_is_what_the_generator_writes_from_the_tracked_results() -> None:
    load("headline.json")
    spec = importlib.util.spec_from_file_location(
        "make_report", ROOT / "scripts" / "make_report.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    text = (ROOT / "RESULTS.md").read_text()
    assert text.startswith(mod.build()), "RESULTS.md is stale: run `make report`"
    for section in ("## Pre-registration", "## Deviations from the pre-registration"):
        assert section in text


def test_h2_by_year_readouts_follow_the_decile_year_cells() -> None:
    """fix4: each method's decile-year cells are the 50 cells H2's rule reads; the worst
    decile-year, each year's worst decile and the descriptive counts re-derive from them."""
    h = load("headline.json")
    h2 = h["H2"]
    years = [str(t) for t in h["test_years"]]
    for c in h2["candidates"]:
        cells = c["decile_years"]
        assert len(cells) == len(years) * 10
        assert {(x["period"], x["decile"]) for x in cells} == {
            (p, d) for p in years for d in range(1, 11)
        }
        worst = min(cells, key=lambda x: x["estimate"])
        assert c["worst_decile_year"]["estimate"] == pytest.approx(worst["estimate"], abs=1e-9)
        assert c["worst_decile_year"]["cells_considered"] == len(cells)
        assert (c["worst_decile_year"]["period"], int(c["worst_decile_year"]["group"])) == (
            worst["period"],
            worst["decile"],
        )
        for p in years:
            yc = [x for x in cells if x["period"] == p]
            w = min(yc, key=lambda x: x["estimate"])
            by = c["worst_decile_by_year"][p]
            assert by["estimate"] == pytest.approx(w["estimate"], abs=1e-9)
            assert int(by["group"]) == w["decile"]
            assert by["n"] == w["n"]
        bt = c["decile_years_below_threshold"]
        thr = h2["threshold"]
        assert bt["cells"] == len(cells)
        assert bt["estimate_below"] == sum(x["estimate"] < thr for x in cells)
        assert bt["reported_ci_wholly_below"] == sum(x["ci"][1] < thr for x in cells)
        assert bt["month_block_ci_wholly_below"] == sum(x["ci_nbhd_month"][1] < thr for x in cells)
        assert (c["worst_decile_year"]["estimate"] >= thr) == (bt["estimate_below"] == 0)


def test_by_year_readouts_match_their_pooled_definitions() -> None:
    """fix4: the by-year H3, H4 and decomposition records are the yearly versions of the pooled
    ones (same arithmetic, same keys), and every test year is there."""
    h = load("headline.json")
    years = [str(t) for t in h["test_years"]]
    for m, rec in h["H3"]["methods"].items():
        for scope in ("bottom_decile", "overall"):
            by = rec[scope]["by_year"]
            assert sorted(by) == years, (m, scope)
            for p, r in by.items():
                ch = r["all"]["estimate"] - r["validated"]["estimate"]
                assert r["change"]["estimate"] == pytest.approx(ch, abs=2e-6)
                assert r["change"]["estimate"] == rec[scope]["yearly_change"][p]["estimate"]
    mem = h["H4"]["memorization_check"]
    for scope in ("bottom_decile", "all_deciles"):
        by = mem[scope]["by_year"]
        assert sorted(by) == years
        for r in by.values():
            d = (
                r["fitting_portion"]["above"]["estimate"]
                - r["calibration_portion"]["above"]["estimate"]
            )
            assert r["above_difference_fitting_minus_calibration"]["estimate"] == pytest.approx(
                d, abs=2e-6
            )
        n_pooled = mem[scope]["fitting_portion"]["n"] + mem[scope]["calibration_portion"]["n"]
        n_years = sum(
            r["fitting_portion"]["n"] + r["calibration_portion"]["n"] for r in by.values()
        )
        assert n_years == n_pooled
    for scope in ("bottom_decile", "all_deciles"):
        assert sorted(h["H4"]["months_since_previous_sale_scp_a"][scope]["by_year"]) == years
    dec = h["H1"]["decomposition"]
    for r in [dec["bottom_decile_pooled"], *dec["bottom_decile_by_year"].values()]:
        nominal = dec["nominal"]
        assert r["shortfall"]["estimate"] == pytest.approx(
            nominal - r["next_year"]["estimate"], abs=2e-6
        )
        assert r["shortfall"]["estimate"] == pytest.approx(
            r["market_movement"]["estimate"] + r["tier_heteroscedasticity"]["estimate"], abs=2e-6
        )
    assert dec["bottom_decile_pooled"]["n_next_year"] == sum(
        r["n_next_year"] for r in dec["bottom_decile_by_year"].values()
    )


def test_results_md_shows_every_h1_to_h4_readout_by_year() -> None:
    """PREREGISTRATION.md sections 5 and 6: every primary readout pooled and by year. Each H1-H4
    section of RESULTS.md names every test year in a by-year table."""
    h = load("headline.json")
    text = (ROOT / "RESULTS.md").read_text()
    heads = ["## H1:", "## H2:", "## H3:", "## H4:", "## Secondary readouts"]
    for a, b in zip(heads, heads[1:], strict=False):
        sec = text[text.index(a) : text.index(b)]
        tables = [line for line in sec.splitlines() if line.startswith("| 20")]
        for t in h["test_years"]:
            assert any(line.startswith(f"| {t} ") for line in tables) or f"| {t} |" in sec, (a, t)
        assert "By test year" in sec, a
