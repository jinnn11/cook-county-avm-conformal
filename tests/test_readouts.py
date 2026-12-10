"""The readout helpers of scripts/04_evaluate.py and 05_robustness.py: group assignment (income
quintiles, repeat sales), bootstrap scores by group, worst groups, the H1 in-window check and the
registered decision rules (PREREGISTRATION.md sections 5-6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from avmcp import bootstrap as B
from avmcp import conformal as C
from avmcp import readouts as R


def test_weighted_cuts_and_assignment() -> None:
    cuts = R.weighted_cuts(np.array([4.0, 1.0, 3.0, 2.0]), np.ones(4), 2)
    assert cuts.tolist() == [2.0]
    groups = R.assign_weighted(np.array([1.0, 2.0, 3.0, 4.0, np.nan]), cuts)
    assert groups.tolist() == [0, 0, 1, 1, 2]  # a value equal to a cut goes down; NaN -> missing
    # weights move the cut; zero-weight values are ignored
    assert R.weighted_cuts(np.array([1.0, 2.0, 3.0]), np.array([3.0, 1.0, 0.0]), 2).tolist() == [
        1.0
    ]
    assert R.weighted_cuts(np.array([1.0, 100.0, 2.0]), np.array([1.0, 0.0, 1.0]), 2).tolist() == [
        1.0
    ]
    q = R.weighted_cuts(np.arange(1.0, 101.0), np.ones(100), 5)
    assert q.tolist() == [20.0, 40.0, 60.0, 80.0]
    assert np.bincount(R.assign_weighted(np.arange(1.0, 101.0), q)).tolist() == [20] * 5
    with pytest.raises(ValueError):
        R.weighted_cuts(np.array([1.0]), np.array([0.0]), 2)


def test_tract_income_uses_the_vintage_else_the_nearest_year_ties_earlier() -> None:
    rows = [
        ("A", "2018", 10.0),
        ("A", "2019", 20.0),
        ("A", "2019", 40.0),
        ("A", "2020", 99.0),
        ("B", "2018", 5.0),
        ("B", "2020", 7.0),
        ("C", "2022", 3.0),
        ("D", None, 1.0),
    ]
    f = pd.DataFrame(rows, columns=["tract", "year", "income"])
    t = R.tract_income_table(f["tract"], f["year"], f["income"], 2019)
    assert t.loc["A", "income"] == 30.0 and t.loc["A", "vintage"] == 2019  # median of the vintage
    assert t.loc["B", "income"] == 5.0 and t.loc["B", "vintage"] == 2018  # tie: the earlier year
    assert t.loc["C", "vintage"] == 2022
    assert "D" not in t.index


def test_earlier_sale_and_window_sales() -> None:
    pin = np.array([1, 1, 2, 1, 3, 3])
    d = pd.DatetimeIndex(
        ["2020-01-01", "2021-01-01", "2020-05-01", "2020-01-01", "2018-03-01", "2019-06-01"]
    )
    assert R.earlier_sale(pin, d).tolist() == [False, True, False, False, False, True]
    validated = np.array([True, True, True, True, False, True])
    last = R.window_sales(pin, d, validated, pd.Timestamp("2019-01-01"), pd.Timestamp("2020-12-31"))
    assert last.to_dict() == {
        1: pd.Timestamp("2020-01-01"),
        2: pd.Timestamp("2020-05-01"),
        3: pd.Timestamp("2019-06-01"),
    }


def toy_frame(n_blocks: int = 80, per: int = 25, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_blocks * per
    block = np.repeat(np.arange(n_blocks), per)
    y = rng.normal(12, 0.5, n)
    center = y + rng.normal(0, 0.3, n)
    return pd.DataFrame(
        {
            "year": np.where(block < n_blocks // 2, 2021, 2022),
            "block_nm": block,
            "y": y,
            "validated": rng.uniform(size=n) < 0.9,
            "decile": rng.integers(0, 10, n),
            "flag": rng.integers(0, 4, n),
            "center_a": center,
            "center_b": center,
            "scp_a_lo": center - 0.45,
            "scp_a_hi": center + 0.45,
        }
    )


def test_scores_match_direct_computation() -> None:
    E = toy_frame()
    boot = B.BlockBootstrap(E["year"].to_numpy(), E["block_nm"].to_numpy(), 200, 1, "toy")
    groupings = R.make_groupings(E, ["decile|validated", "overall|all", "decile_x_flag|all"])
    sc = R.Scores(E, "scp_a", boot, groupings, 0.10)
    covered = (E["y"] >= E["scp_a_lo"]) & (E["y"] <= E["scp_a_hi"])
    above = E["y"] > E["scp_a_hi"]
    v = E["validated"]
    for period, sel in (("2021", E["year"] == 2021), ("pooled", np.ones(len(E), bool))):
        for d in (0, 9):
            cell = sel & v & (E["decile"] == d)
            assert sc.rate("decile|validated", period, [d]).point == pytest.approx(
                covered[cell].mean()
            )
            assert sc.rate("decile|validated", period, [d], "above").point == pytest.approx(
                above[cell].mean()
            )
            assert sc.n("decile|validated", period, [d]) == cell.sum()
        assert sc.rate("overall|all", period).point == pytest.approx(covered[sel].mean())
    # decile x flag: decile 1 with flag types 0 and 2
    cell = (E["decile"] == 0) & E["flag"].isin([0, 2])
    assert sc.rate("decile_x_flag|all", "pooled", [0, 2]).point == pytest.approx(
        covered[cell].mean()
    )
    st = sc.rate("decile|validated", "pooled", [0])
    lo, hi = B.percentile_ci(st.reps)
    assert lo < st.point < hi
    # every replicate of a group's coverage is a proper share
    assert np.nanmin(st.reps) >= 0 and np.nanmax(st.reps) <= 1
    js = R.cell_json(sc, "decile|validated", "pooled", 0)
    assert set(js) >= {"n", "coverage", "coverage_ci", "below", "above", "mean_log_width"}
    small = R.cell_json(sc, "decile_x_flag|all", "2021", [5 * 4 + 3])  # a cell below MIN_CELL
    assert set(small) == {"n"} and small["n"] < R.MIN_CELL


def test_worst_cell_takes_the_lowest_eligible_point_and_the_ci_of_the_minimum() -> None:
    E = toy_frame()
    E.loc[E["decile"] == 3, "scp_a_hi"] -= 0.4  # decile 4 under-covers
    boot = B.BlockBootstrap(E["year"].to_numpy(), E["block_nm"].to_numpy(), 200, 2, "toy")
    g = R.make_groupings(E, ["decile|validated"])
    sc = R.Scores(E, "scp_a", boot, g, 0.10)
    w = R.worst_cell(sc, "decile|validated", ["2021", "2022"], min_n=50)
    assert w["group"] == "4"
    assert w["estimate"] == min(sc.rate("decile|validated", p, [3]).point for p in ("2021", "2022"))
    assert w["ci_of_minimum"][0] <= w["estimate"]
    assert R.worst_cell(sc, "decile|validated", ["2021"], min_n=10_000) is None


def test_in_window_rate_averages_the_two_directions() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    W = pd.DataFrame(
        {
            "origin": np.repeat([2021, 2022], n // 2),
            "y": rng.normal(0, 1, n),
            "yhat": np.zeros(n),
            "half": rng.uniform(size=n) < 0.5,
            "decile_a": rng.integers(0, 10, n),
            "block_nm": rng.integers(0, 300, n),
        }
    )
    boot = B.BlockBootstrap(W["origin"].to_numpy(), W["block_nm"].to_numpy(), 100, 4, "win")
    gs = R.in_window_sums(W, boot, 0.10, 10)
    s = np.abs(W["y"] - W["yhat"]).to_numpy()
    h = W["half"].to_numpy()
    o = W["origin"].to_numpy() == 2021
    q1 = C.conformal_quantile(s[o & h], 0.10)
    q2 = C.conformal_quantile(s[o & ~h], 0.10)
    d0 = W["decile_a"].to_numpy() == 0
    expect = 0.5 * ((s[o & ~h & d0] <= q1).mean() + (s[o & h & d0] <= q2).mean())
    assert R.in_window_rate(gs, "2021", [0], 10).point == pytest.approx(expect)


def test_reported_ci_rule() -> None:
    assert R.reported_ci([0.1, 0.2], None, 0.25)["ci_source"] == "nbhd_month"
    wide = R.reported_ci([0.1, 0.2], [0.08, 0.24], 0.25)
    assert wide["ci"] == [0.08, 0.24] and wide["ci_source"] == "nbhd_year"
    assert wide["ci_nbhd_month"] == [0.1, 0.2]
    near = R.reported_ci([0.1, 0.2], [0.09, 0.215], 0.25)  # 25% wider: not more than 25%
    assert near["ci"] == [0.1, 0.2] and near["ci_source"] == "nbhd_month"


def test_h1_decision() -> None:
    assert R.h1_decision(0.85, [0.01, 0.05], 0.88)["supported"]
    assert not R.h1_decision(0.88, [0.01, 0.05], 0.88)["supported"]  # not below 88%
    assert not R.h1_decision(0.80, [-0.01, 0.05], 0.88)["supported"]
    d = R.h1_decision(0.80, [-0.06, -0.01], 0.88)  # a reversed gap also excludes zero
    assert d["gap_ci_excludes_zero"] and d["supported"]


def test_h2_selection_fallback_and_leave_one_year_out() -> None:
    cands = [
        {"method": "a", "worst": 0.90, "width": 1.0},
        {"method": "b", "worst": 0.89, "width": 0.8},
        {"method": "c", "worst": 0.92, "width": 0.8},
        {"method": "d", "worst": 0.70, "width": 0.5},
    ]
    assert R.h2_select(cands, 0.88)["method"] == "c"  # narrowest; tie -> higher worst
    assert R.h2_select(cands, 0.95) is None
    assert R.h2_fallback(cands)["method"] == "c"
    per_year = {"a": {1: 0.90, 2: 0.80, 3: 0.90}, "b": {1: 0.89, 2: 0.89, 3: 0.85}}
    width = {"a": {1: 0.5, 2: 0.5, 3: 0.5}, "b": {1: 0.7, 2: 0.7, 3: 0.7}}
    out = {r["held_out"]: r for r in R.h2_loyo(per_year, width, [1, 2, 3], 0.88)}
    assert out[2]["chosen"] == "a" and out[2]["qualified_on_other_years"]  # a is narrower
    assert (
        out[1]["chosen"] == "b" and not out[1]["qualified_on_other_years"]
    )  # fallback: 0.85 > 0.80
    assert out[3]["chosen"] == "b" and out[3]["qualified_on_other_years"]


def test_h3_h4_and_memorization_rules() -> None:
    assert R.h3_framing([-0.05, -0.01]) == "detectable"
    assert R.h3_framing([-0.05, 0.0]) == "no detectable effect"
    assert R.h4_decision([0.01, 0.2]) and not R.h4_decision([0.0, 0.2])
    assert R.memorization_decision([0.01, 0.08], 0.05) == "anchoring supported"
    assert R.memorization_decision([-0.03, 0.04], 0.05) == "alike"
    assert R.memorization_decision([-0.03, 0.07], 0.05) == "inconclusive"
