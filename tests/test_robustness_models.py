"""Slow: the robustness models (R5, R11) and their predictions use only data before their test
year; R5's calibration and fitting rows are disjoint as rows while some homes sit on both sides
(the leak R5 measures); R11's models are the only ones with acs5_* inputs. Needs data/."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from avmcp import point as P
from avmcp.config import DATA_DIR

pytestmark = pytest.mark.slow

ROBUST_PRED_DIR = DATA_DIR / "robustness"


def sidecars() -> list:
    found = sorted(p for d in ("r5", "r11") for p in (P.MODEL_DIR / d).glob("origin_*/*.json"))
    if not found:
        pytest.skip("no robustness models here (run scripts/05_robustness.py --fit)")
    return found


def test_robustness_models_fit_before_their_test_year() -> None:
    for path in sidecars():
        d = json.loads(path.read_text())
        t = int(d["origin"])
        assert path.parent.name == f"origin_{t}"
        assert d["window_end"] == (f"{t - 1}-06-30" if d["arm"] == "b" else f"{t - 1}-12-31")
        assert d["fit_dates"][1] < f"{t}-01-01" and d["early_stopping_dates"][1] < f"{t}-01-01"
        assert d["fit_dates"][0] >= f"{t - 4}-01-01"
        if d["arm"] == "b":
            assert d["fit_dates"][1] <= f"{t - 1}-06-30"
        kind = path.parent.parent.name
        assert d["split"] == (
            "row_level" if kind == "r5" else ("pin_grouped" if d["arm"] == "a" else "time_ordered")
        )
        assert d["features"] == ("full+acs5" if kind == "r11" else "full")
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


def test_r11_predictions_line_up_with_the_primary_rows() -> None:
    files = sorted(ROBUST_PRED_DIR.glob("r11_origin_*.parquet"))
    if not files:
        pytest.skip("no R11 predictions here")
    for path in files:
        t = int(path.stem.rsplit("_", 1)[1])
        f = pd.read_parquet(path)
        prim = pd.read_parquet(P.PRED_DIR / f"origin_{t}.parquet", columns=["row_id"])
        assert f["row_id"].tolist() == prim["row_id"].tolist()
        assert f[["r11_a", "r11_b"]].notna().all().all()
