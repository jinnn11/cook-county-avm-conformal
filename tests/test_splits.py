"""Salt-independent split keys (docs/decisions.md 29) and the rolling-origin guards (PREREGISTRATION.md section 2.5).

Fast tests use synthetic IDs and dates; tests marked slow check the fetched file and the saved
models, and tests/test_contract.py checks the split buckets of the fetched files.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from avmcp import data as D
from avmcp import point as P
from avmcp import splits as S
from avmcp.config import RESULTS_DIR

KEY = "cook-county-avm-conformal/split-key/v1"
BITS = 14
# Synthetic parcel numbers, built at run time (no PIN-shaped literal in the repo).
PINS = ["17031" + "01010" + "0000", "9" * 14, "1" * 14]


def test_config_matches_the_pinned_key(cfg: dict) -> None:
    assert cfg["splits"] == {"key": KEY, "bucket_bits": BITS}


def test_id_buckets_are_fixed_and_salt_free() -> None:
    # Golden values: a change to the key, the hash or the bit layout changes every split.
    assert D.id_buckets(PINS, KEY, "pin", BITS).tolist() == [15500, 14454, 3985]
    assert D.id_buckets(PINS, KEY, "doc", BITS).tolist() == [11726, 892, 15177]
    # whitespace is stripped, missing stays missing
    out = D.id_buckets([PINS[0] + " ", None], KEY, "pin", BITS)
    assert out.iloc[0] == 15500 and pd.isna(out.iloc[1])


def test_salted_ids_change_with_the_salt_but_buckets_do_not() -> None:
    a = D.salted_ids(PINS, b"a" * 32, "pin")
    b = D.salted_ids(PINS, b"b" * 32, "pin")
    assert (a != b).all()
    assert D.id_buckets(PINS, KEY, "pin", BITS).equals(D.id_buckets(PINS, KEY, "pin", BITS))


def test_split_share_grouping_and_independence() -> None:
    buckets = np.arange(2**BITS)
    cal = S.in_split(buckets, 0.20, 20261209, "arm_a_calibration", BITS)
    es = S.in_split(buckets, 0.10, 20261209, "arm_a_early_stopping", BITS)
    assert abs(cal.mean() - 0.20) < 0.01
    assert abs(es.mean() - 0.10) < 0.01
    # different purposes are (close to) independent
    assert abs((cal & es).mean() - 0.02) < 0.005
    # same seed and purpose: same split; another seed: another split
    assert (S.in_split(buckets, 0.20, 20261209, "arm_a_calibration", BITS) == cal).all()
    assert (S.in_split(buckets, 0.20, 1, "arm_a_calibration", BITS) != cal).any()
    # rows of one bucket (one home's sales) always land on the same side
    rows = np.array([5, 5, 5, 77, 77])
    side = S.in_split(rows, 0.5, 20261209, "any", BITS)
    assert side[0] == side[1] == side[2] and side[3] == side[4]


def test_split_rejects_missing_or_out_of_range_buckets() -> None:
    with pytest.raises(ValueError, match="missing"):
        S.in_split(pd.array([1, None], dtype="Int32"), 0.2, 1, "x", BITS)
    with pytest.raises(ValueError, match="outside"):
        S.in_split(np.array([2**BITS]), 0.2, 1, "x", BITS)
    with pytest.raises(ValueError, match="outside"):
        S.in_split(np.array([-1]), 0.2, 1, "x", BITS)


def _frame(salt: bytes) -> pd.DataFrame:
    pins = [PINS[0], PINS[1], PINS[0], PINS[2]]
    docs = ["d1", "d2", "d3", "d4"]
    return pd.DataFrame(
        {
            "pin_id": D.salted_ids(pins, salt, "pin"),
            "doc_id": D.salted_ids(docs, salt, "doc"),
            "pin_bucket": D.id_buckets(pins, KEY, "pin", BITS),
            "meta_sale_price": [100_000.0, 250_000.0, 120_000.0, 90_000.0],
            "meta_class": pd.Categorical(["203", "211", "203", "202"]),
        }
    )


def test_content_fingerprint_ignores_the_salt_but_not_the_content() -> None:
    a, b = _frame(b"a" * 32), _frame(b"b" * 32)
    assert not a["pin_id"].equals(b["pin_id"])
    assert D.content_fingerprint(a) == D.content_fingerprint(b)
    changed = a.copy()
    changed.loc[3, "meta_sale_price"] = 91_000.0
    assert D.content_fingerprint(changed) != D.content_fingerprint(a)
    regrouped = a.copy()  # the fourth sale now belongs to the first home
    regrouped.loc[3, "pin_id"] = a.loc[0, "pin_id"]
    assert D.content_fingerprint(regrouped) != D.content_fingerprint(a)


# ------------------------------------------------------------- rolling origins


@pytest.mark.parametrize("t", [2020, 2021, 2022, 2023, 2024, 2025])
def test_origin_windows(cfg: dict, t: int) -> None:
    o = P.make_origin(t, cfg)
    assert o.window_start == pd.Timestamp(f"{t - 4}-01-01")
    assert o.window_end == pd.Timestamp(f"{t - 1}-12-31")
    assert o.b_fit_end == pd.Timestamp(f"{t - 1}-06-30")
    assert o.b_cal_start == pd.Timestamp(f"{t - 1}-07-01")
    assert o.b_es_start == pd.Timestamp(f"{t - 1}-04-01")
    assert o.b_es_fit_end == pd.Timestamp(f"{t - 1}-03-31")
    assert max(o.window_end, o.b_fit_end) < pd.Timestamp(f"{t}-01-01")


def _sales(n: int = 6000, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 6 * 365, n), unit="D")
    return pd.DataFrame(
        {
            "meta_sale_date": dates,
            "sale_year": dates.year,
            "pin_bucket": rng.integers(0, 2**BITS, n),
            "sv_algo_outlier": rng.random(n) < 0.06,
        }
    )


def test_arm_a_is_pin_grouped_and_covers_the_window(cfg: dict) -> None:
    df = _sales()
    o = P.make_origin(2021, cfg)
    a = P.arm_a_masks(df, o, cfg)
    win = P.window_mask(df, o)
    b = df["pin_bucket"].to_numpy()
    assert not set(b[a["fit"]]) & set(b[a["cal"]])  # no home on both sides
    assert not (a["fit"] & a["cal"]).any() and ((a["fit"] | a["cal"]) == win).all()
    assert not (a["es"] & ~a["fit"]).any()
    assert abs(a["cal"].sum() / win.sum() - 0.20) < 0.03
    assert abs(a["es"].sum() / a["fit"].sum() - 0.10) < 0.03
    assert not df["sv_algo_outlier"].to_numpy()[win].any()  # validated sales only
    # each origin draws its own split
    a22 = P.arm_a_masks(df, P.make_origin(2022, cfg), cfg)
    both = win & P.window_mask(df, P.make_origin(2022, cfg))
    assert (a["cal"][both] != a22["cal"][both]).any()


def test_arm_b_and_test_are_time_ordered(cfg: dict) -> None:
    df = _sales()
    o = P.make_origin(2021, cfg)
    m = P.arm_b_masks(df, o)
    d = pd.DatetimeIndex(df["meta_sale_date"])
    test = P.test_mask(df, o)
    assert d[m["fit"]].max() <= o.b_fit_end < o.b_cal_start <= d[m["cal"]].min()
    assert d[m["cal"]].max() <= o.window_end < d[test].min()
    assert d[m["es"]].min() >= o.b_es_start and not (m["es"] & ~m["fit"]).any()
    assert test.sum() == (df["sale_year"] == 2021).sum()  # flagged test sales are kept
    assert df["sv_algo_outlier"].to_numpy()[test].any()


def test_sigma_folds_are_pin_grouped(cfg: dict) -> None:
    df = _sales()
    f = P.sigma_folds(df, P.make_origin(2021, cfg), cfg)
    assert set(np.unique(f)) == {0, 1, 2}
    per_bucket = pd.Series(f).groupby(df["pin_bucket"].to_numpy()).nunique()
    assert (per_bucket == 1).all()


def test_tuning_used_only_the_2020_origin() -> None:
    path = RESULTS_DIR / "tuning.json"
    if not path.exists():
        pytest.skip("results/tuning.json is written by `make tune`")
    tun = json.loads(path.read_text())
    assert tun["origin"]["test_year"] == 2020
    for rng in tun["row_dates"].values():
        assert rng[1] < "2020-01-01"
    assert tun["row_dates"]["scored"] == ["2019-07-01", "2019-12-31"]
    assert tun["configs_run"] == tun["configs_in_grid"] or tun["fallback_learning_rate_fixed"]


@pytest.mark.slow
def test_real_origins_respect_the_guards(cfg: dict, sample2026: pd.DataFrame) -> None:
    """On the fetched file: arm A PIN-disjoint (by hashed PIN), arm B and test ordered, and no
    window row from the test year, for every origin."""
    d = pd.DatetimeIndex(sample2026["meta_sale_date"])
    pins = sample2026["pin_id"].to_numpy()
    for t in [2020, *cfg["protocol"]["test_years"]]:
        o = P.make_origin(t, cfg)
        a = P.arm_a_masks(sample2026, o, cfg)
        b = P.arm_b_masks(sample2026, o)
        test = P.test_mask(sample2026, o)
        assert not set(pins[a["fit"]]) & set(pins[a["cal"]]), t
        assert d[b["fit"]].max() < d[b["cal"]].min() <= d[b["cal"]].max() < d[test].min(), t
        assert d[a["fit"] | a["cal"]].max() < pd.Timestamp(f"{t}-01-01"), t
        assert d[a["fit"] | a["cal"] | b["fit"] | b["cal"]].min() >= pd.Timestamp(f"{t - 4}-01-01")


@pytest.mark.slow
def test_saved_models_trend_and_cut_points_never_see_the_test_year(cfg: dict) -> None:
    """Every saved model's fitting rows (which also feed its trend index) and every origin's
    decile cut points (arm B calibration rows) end before the test year."""
    if not P.MODEL_DIR.exists():
        pytest.skip("no models yet")
    seen = 0
    for side in sorted(P.MODEL_DIR.glob("origin_*/*.json")):
        meta = json.loads(side.read_text())
        t = int(meta["origin"])
        if "fit_dates" in meta:
            assert meta["fit_dates"][1] < f"{t}-01-01", side.name
            end = (
                P.make_origin(t, cfg).window_end
                if meta["arm"] == "a"
                else P.make_origin(t, cfg).b_fit_end
            )
            assert meta["fit_dates"][1] <= str(end.date()), side.name
            seen += 1
    assert seen
    for path in sorted(P.PRED_DIR.glob("origin_*.parquet")):
        t = int(path.stem.split("_")[1])
        pr = pd.read_parquet(path, columns=["sale_date", "in_cal_b", "in_test"])
        assert pr.loc[pr["in_cal_b"], "sale_date"].max() < pd.Timestamp(f"{t}-01-01")
        assert (pr.loc[pr["in_test"], "sale_date"].dt.year == t).all()
