"""Trend correction (spec 5.3 guard 6, 6.2; test list 11.3): zero for every in-window row, linear
after the window end, and computed from fitting rows of the last 24 months only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from avmcp import point as P

END = pd.Timestamp("2020-12-31")
OFFSET = -17166  # time_sale_day = days since 1970-01-01 + OFFSET, as in the 2026 file


def frame(start: str, end: pd.Timestamp = END) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    dates = pd.date_range(start, end, freq="D")
    X = pd.DataFrame({"time_sale_day": P.epoch_days(dates).astype(float) + OFFSET, "x": 1.0})
    return X, dates


def linear_model(per_month: float):
    """A model whose prediction rises `per_month` log points per month of time_sale_day."""
    return lambda X: per_month * X["time_sale_day"].to_numpy() / P.DAYS_PER_MONTH


def test_correction_is_zero_inside_the_window_and_linear_after() -> None:
    inside = pd.date_range("2017-01-01", END, freq="7D")
    assert np.all(P.trend_correction(inside, END, 0.01) == 0)
    assert P.trend_correction(pd.DatetimeIndex([END]), END, 0.01)[0] == 0
    days = np.arange(0, 550, 30)  # sale days count whole days after the window end
    after = END + pd.to_timedelta(days, unit="D")
    expected = 0.01 * days / P.DAYS_PER_MONTH
    np.testing.assert_allclose(P.trend_correction(after, END, 0.01), expected, atol=1e-12)
    np.testing.assert_allclose(np.diff(P.trend_correction(after, END, 0.01), 2), 0, atol=1e-12)
    # a negative slope is extrapolated the same way: only forward, never into the window
    assert np.all(P.trend_correction(inside, END, -0.02) == 0)


def test_months_after_counts_from_the_window_end() -> None:
    d = pd.DatetimeIndex(["2020-06-30", "2020-07-01", "2021-12-31"])
    m = P.months_after(d, pd.Timestamp("2020-06-30"))
    assert m[0] == 0
    assert m[1] == pytest.approx(1 / P.DAYS_PER_MONTH)
    assert m[2] == pytest.approx(549 / P.DAYS_PER_MONTH)  # about 18 months: arm B's last test day


def test_trend_index_recovers_a_known_slope_from_the_last_24_months() -> None:
    X, dates = frame("2017-01-01")
    y = 0.02 * np.asarray(P.month_index(dates, END), dtype=float)
    end_value = P.day_value(END, OFFSET)
    out = P.trend_index(linear_model(0.01), X, dates, y, END, end_value, months=24)
    assert out["months"] == 24 and out["first_month_index"] == -23
    assert out["rows"] == int((dates >= pd.Timestamp("2019-01-01")).sum())
    assert out["slope"] == pytest.approx(0.01, rel=0.03)  # month lengths differ by a few days
    assert out["slope_raw_median_price"] == pytest.approx(0.02)


def test_rows_before_the_24_months_do_not_enter_the_index() -> None:
    X, dates = frame("2017-01-01")
    end_value = P.day_value(END, OFFSET)
    old = np.asarray(dates < pd.Timestamp("2019-01-01"))

    def spiky(Z: pd.DataFrame) -> np.ndarray:
        base = linear_model(0.01)(Z)
        early = Z["time_sale_day"].to_numpy() < P.day_value(pd.Timestamp("2019-01-01"), OFFSET)
        return base + np.where(early, 5.0, 0.0)

    y = np.where(old, 9.0, 0.0)
    a = P.trend_index(linear_model(0.01), X, dates, y, END, end_value)
    b = P.trend_index(spiky, X, dates, y, END, end_value)
    assert a["slope"] == pytest.approx(b["slope"])
    assert a["slope_raw_median_price"] == pytest.approx(0.0)


def test_trend_index_refuses_rows_after_the_window_end() -> None:
    X, dates = frame("2020-01-01", END + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="inside the fitting window"):
        P.trend_index(linear_model(0.01), X, dates, np.zeros(len(X)), END, 0.0)


def test_forward_view_freezes_only_rows_after_the_end() -> None:
    X, dates = frame("2020-12-01", pd.Timestamp("2021-01-31"))
    end_value = P.day_value(END, OFFSET)
    F = P.forward_view(X, end_value)
    inside = np.asarray(dates <= END)
    np.testing.assert_array_equal(F["time_sale_day"][inside], X["time_sale_day"][inside])
    assert (F["time_sale_day"][~inside] == end_value).all()
    assert (X["time_sale_day"][~inside] > end_value).all()  # the input is not modified


@pytest.mark.slow
def test_saved_trend_indices_use_only_fitting_rows_of_the_last_24_months(
    cfg: dict, sample2026: pd.DataFrame
) -> None:
    """Spec 11.3 (fitting rows only), on the saved models: `trend_index` refuses rows after the
    window end, but arm A's calibration homes sit inside the window, so only the caller keeps them
    out. For every saved model with a trend, the sidecar's row count must equal the fitting rows of
    the window's last 24 months, recomputed from the arm's masks; for arm A that is fewer than all
    window rows of those months."""
    if not P.MODEL_DIR.exists():
        pytest.skip("no models yet")
    d = pd.DatetimeIndex(sample2026["meta_sale_date"])
    months = int(cfg["point_model"]["trend"]["window_months"])
    seen = 0
    for side in sorted(P.MODEL_DIR.glob("origin_*/*.json")):
        meta = json.loads(side.read_text())
        if "trend" not in meta:
            continue
        o = P.make_origin(int(meta["origin"]), cfg)
        if meta["arm"] == "a":
            fit, end = P.arm_a_masks(sample2026, o, cfg)["fit"], o.window_end
        else:
            fit, end = P.arm_b_masks(sample2026, o)["fit"], o.b_fit_end
        recent = (P.month_index(d, end) > -months) & np.asarray(d <= end)
        assert meta["trend"]["rows"] == int((fit & recent).sum()), side
        if meta["arm"] == "a":
            assert meta["trend"]["rows"] < int((P.window_mask(sample2026, o) & recent).sum())
        seen += 1
    assert seen >= 2 + 4 * 5  # full_a/full_b for 2020; full and basic, both arms, for 2021-2025
