"""Slow: the robustness models (R5, R11; R6, R9 and R10 when `make robust` ran with ROBUST=all)
and their predictions use only data before their test year; R5's calibration and fitting rows are
disjoint as rows while some homes sit on both sides (the leak R5 measures); R11's models are the
only ones with acs5_* inputs and R9's the only ones with the lagged index; R6 draws other
calibration homes; R10's windows start with the file. Needs data/."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from avmcp import point as P
from avmcp.config import DATA_DIR

pytestmark = pytest.mark.slow

ROBUST_PRED_DIR = DATA_DIR / "robustness"
KINDS = ("r5", "r6", "r9", "r10", "r11")
FEATURES = {"r9": "full+ihs_lag1", "r11": "full+acs5"}
FIRST_DAY = "2017-01-01"  # the file's first sale year: where R10's windows start


def sidecars() -> list:
    found = sorted(p for d in KINDS for p in (P.MODEL_DIR / d).glob("origin_*/*.json"))
    if not found:
        pytest.skip("no robustness models here (run scripts/05_robustness.py --fit)")
    return found


def expected_split(kind: str, d: dict) -> str | None:
    if kind == "r5":
        return "row_level"
    if kind == "r6":
        return f"pin_grouped_seed{d['model'].rsplit('seed', 1)[1]}"
    if kind == "r10":
        return None  # fitted by scripts/02_point_models.py, whose sidecars name no split
    return "pin_grouped" if d["arm"] == "a" else "time_ordered"


def test_robustness_models_fit_before_their_test_year() -> None:
    for path in sidecars():
        d = json.loads(path.read_text())
        t = int(d["origin"])
        kind = path.parent.parent.name
        assert path.parent.name == f"origin_{t}"
        if "arm" not in d:  # sigma-hat's cross-fitting folds (R10) record rows only
            assert kind == "r10" and d["model"].startswith("sigma_fold"), path
            continue
        assert d["window_end"] == (f"{t - 1}-06-30" if d["arm"] == "b" else f"{t - 1}-12-31")
        assert d["fit_dates"][1] < f"{t}-01-01" and d["early_stopping_dates"][1] < f"{t}-01-01"
        if kind == "r10":
            assert FIRST_DAY <= d["fit_dates"][0] < f"{t - 4}-01-01", path
        else:
            assert d["fit_dates"][0] >= f"{t - 4}-01-01", path
        if d["arm"] == "b":
            assert d["fit_dates"][1] <= f"{t - 1}-06-30"
        assert d.get("split") == expected_split(kind, d), path
        assert d["features"] == FEATURES.get(kind, "full"), path
        if d["model"].startswith("full_"):
            assert d["trend"]["months"] == 24


def test_r5_rows_are_disjoint_and_some_homes_straddle_the_split() -> None:
    files = sorted(ROBUST_PRED_DIR.glob("r5_origin_*.parquet"))
    if not files:
        pytest.skip("no R5 predictions here")
    for path in files:
        t = int(path.stem.rsplit("_", 1)[1])
        f = pd.read_parquet(path)
        cal, fit, test = f["in_cal_r5"], f["in_fit_r5"], f["in_test"]
        assert not (cal & fit).any() and not (test & (cal | fit)).any()
        assert (pd.DatetimeIndex(f.loc[cal, "sale_date"]).year < t).all()
        assert (pd.DatetimeIndex(f.loc[test, "sale_date"]).year == t).all()
        share = f.loc[cal, "home_in_fit_r5"].mean()
        assert 0.02 < share < 0.5, share  # the row-level split puts some homes on both sides
        assert f["r5_a"].notna().all()


def test_r11_and_r9_predictions_line_up_with_the_primary_rows() -> None:
    files = sorted(ROBUST_PRED_DIR.glob("r11_origin_*.parquet")) + sorted(
        ROBUST_PRED_DIR.glob("r9_origin_*.parquet")
    )
    if not files:
        pytest.skip("no R11 or R9 predictions here")
    for path in files:
        kind, t = path.stem.split("_origin_")
        f = pd.read_parquet(path)
        prim = pd.read_parquet(P.PRED_DIR / f"origin_{t}.parquet", columns=["row_id"])
        assert f["row_id"].tolist() == prim["row_id"].tolist()
        assert f[[f"{kind}_a", f"{kind}_b"]].notna().all().all()


def test_r6_draws_other_calibration_homes_before_the_test_year() -> None:
    files = sorted(ROBUST_PRED_DIR.glob("r6_seed*_origin_*.parquet"))
    if not files:
        pytest.skip("no R6 predictions here")
    for path in files:
        t = int(path.stem.rsplit("_", 1)[1])
        f = pd.read_parquet(path)
        prim = pd.read_parquet(P.PRED_DIR / f"origin_{t}.parquet", columns=["row_id", "in_cal_a"])
        cal, test = f["in_cal_r6"].to_numpy(dtype=bool), f["in_test"].to_numpy(dtype=bool)
        assert not (cal & test).any()
        assert (pd.DatetimeIndex(f.loc[cal, "sale_date"]).year < t).all()
        assert (pd.DatetimeIndex(f.loc[test, "sale_date"]).year == t).all()
        assert f.loc[cal | test, "r6_a"].notna().all()
        overlap = f.loc[cal, "row_id"].isin(set(prim.loc[prim["in_cal_a"], "row_id"])).mean()
        assert 0.1 < overlap < 0.3, overlap  # an independent 20% draw, not the primary split


def test_r10_keeps_the_primary_arm_b_calibration_and_test_rows() -> None:
    files = sorted(ROBUST_PRED_DIR.glob("r10_origin_*.parquet"))
    if not files:
        pytest.skip("no R10 predictions here")
    for path in files:
        t = int(path.stem.rsplit("_", 1)[1])
        f = pd.read_parquet(path)
        prim = pd.read_parquet(P.PRED_DIR / f"origin_{t}.parquet")
        for col in ("in_cal_b", "in_test"):
            assert f.loc[f[col], "row_id"].tolist() == prim.loc[prim[col], "row_id"].tolist()
        used = f["in_cal_a"] | f["in_cal_b"] | f["in_test"]
        cols = ["full_a", "full_b", "q05_b", "q95_b", "sigma_b"]
        assert f.loc[used, cols].notna().all().all()
        assert f["in_cal_a"].sum() > prim["in_cal_a"].sum()  # a longer window, more homes
