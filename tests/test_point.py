"""Point-model helpers: feature matrix, grid order, LightGBM settings, fit-and-save checks."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from avmcp import groups as G
from avmcp import point as P


def test_feature_frame_types_and_fixed_levels() -> None:
    df = pd.DataFrame(
        {
            "meta_class": pd.array(["203", "211", None, "299"], dtype="string"),
            "ccao_is_corner_lot": pd.array([True, False, None, True], dtype="boolean"),
            "char_bldg_sf": [1200, 900, 1500, 1100],
        }
    )
    levels = {"meta_class": ["202", "203", "211"]}
    X = P.feature_frame(df, ["meta_class", "ccao_is_corner_lot", "char_bldg_sf"], levels)
    assert isinstance(X["meta_class"].dtype, pd.CategoricalDtype)
    assert list(X["meta_class"].cat.categories) == ["202", "203", "211"]
    # a level outside the dictionary is missing, not a new category
    assert X["meta_class"].isna().tolist() == [False, False, True, True]
    np.testing.assert_array_equal(X["ccao_is_corner_lot"].to_numpy(), [1.0, 0.0, np.nan, 1.0])
    assert X["char_bldg_sf"].dtype == np.float64
    assert P.category_levels(df, ["meta_class"]) == {"meta_class": ["203", "211", "299"]}


def test_time_offset_must_be_constant() -> None:
    dates = pd.to_datetime(["2017-01-01", "2020-06-30"])
    df = pd.DataFrame({"meta_sale_date": dates, "time_sale_day": P.epoch_days(dates) - 17166.0})
    assert P.time_day_offset(df) == -17166
    assert P.day_value(pd.Timestamp("2017-01-01"), -17166) == 1.0
    df.loc[1, "time_sale_day"] += 1
    with pytest.raises(ValueError):
        P.time_day_offset(df)


def test_grid_has_32_configs_with_the_fallback_learning_rate_first(cfg: dict) -> None:
    grid = P.grid_configs(cfg)
    assert len(grid) == 32 == len({P.config_name(c) for c in grid})
    lrs = [c["learning_rate"] for c in grid]
    assert lrs[:16] == [0.05] * 16 and lrs[16:] == [0.03] * 16


def test_lgb_params_are_deterministic_and_capped(cfg: dict) -> None:
    s = {"num_leaves": 63, "learning_rate": 0.05, "min_data_in_leaf": 20}
    p = P.lgb_params(s, "regression", cfg)
    assert p["num_threads"] == 5 and p["deterministic"] and p["metric"] == "l2"
    q = P.lgb_params(s, "quantile", cfg, alpha=0.05)
    assert q["alpha"] == 0.05 and q["metric"] == "quantile"
    with pytest.raises(ValueError):
        P.lgb_params(s, "quantile", cfg)


def _toy(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {"char_bldg_sf": rng.uniform(500, 3000, n), "time_sale_day": rng.uniform(1, 900, n)}
    )
    y = 11 + X["char_bldg_sf"].to_numpy() / 1000 + rng.normal(0, 0.2, n)
    return X, y


def test_early_stopping_then_refit_on_the_whole_fitting_portion(cfg: dict) -> None:
    X, y = _toy()
    fit = np.ones(len(y), dtype=bool)
    es = np.arange(len(y)) % 10 == 0
    params = P.lgb_params(
        {"num_leaves": 7, "learning_rate": 0.1, "min_data_in_leaf": 20}, "regression", cfg
    )
    booster, info = P.fit_early_stopping_refit(X, y, fit, es, params, max_rounds=300, patience=10)
    assert booster.current_iteration() == info["best_iteration"] < 300
    assert info["rows_fit"] == len(y) and info["rows_early_stopping"] == int(es.sum())
    with pytest.raises(ValueError, match="part of the fitting portion"):
        P.fit_early_stopping_refit(X, y, ~es, es, params, max_rounds=10, patience=5)


def test_check_and_save_refuses_excluded_inputs(cfg: dict, tmp_path) -> None:
    X, y = _toy()
    params = P.lgb_params(
        {"num_leaves": 7, "learning_rate": 0.1, "min_data_in_leaf": 20}, "regression", cfg
    )
    ok = P.fit_fixed_rounds(X, y, np.ones(len(y), dtype=bool), params, 5)
    P.check_and_save(ok, tmp_path / "ok.txt", {"key": "k"})
    assert (tmp_path / "ok.txt").read_text().startswith("tree")
    assert json.loads((tmp_path / "ok.json").read_text()) == {"key": "k"}
    assert P.load_cached(tmp_path / "ok.txt", "k") is not None
    assert P.load_cached(tmp_path / "ok.txt", "other key") is None
    bad = P.fit_fixed_rounds(
        X.rename(columns={"char_bldg_sf": "meta_cdu"}), y, np.ones(len(y), dtype=bool), params, 5
    )
    with pytest.raises(ValueError, match="outside the whitelist"):
        P.check_and_save(bad, tmp_path / "bad.txt", {"key": "k"})
    assert not (tmp_path / "bad.txt").exists()


def test_fit_key_changes_with_rows_params_and_input_content(cfg: dict) -> None:
    m1 = np.array([True, False, True])
    m2 = np.array([True, True, True])
    p = P.lgb_params({"num_leaves": 7}, "regression", cfg)

    def key(params=p, cols=("a",), mask=m1, inputs="d1", **extra) -> str:
        return P.fit_key(params, list(cols), mask, inputs=inputs, **extra)

    assert key() == key(mask=m1.copy())
    assert key() != key(mask=m2)
    assert key() != key(params=P.lgb_params({"num_leaves": 9}, "regression", cfg))
    assert key() != key(cols=("a", "b"))
    assert key() != key(inputs="d2")  # same rows and settings, different data
    assert key() != key(stage="tune")
    with pytest.raises(TypeError):
        P.fit_key(p, ["a"], m1)  # the input digest is required


def _frame() -> tuple[pd.DataFrame, np.ndarray, pd.DatetimeIndex, dict[str, list[str]]]:
    df = pd.DataFrame(
        {
            "meta_class": pd.array(["203", "211", "203", "202"], dtype="string"),
            "char_bldg_sf": [1200.0, 900.0, 1500.0, 1100.0],
        }
    )
    levels = P.category_levels(df, ["meta_class"])
    X = P.feature_frame(df, ["meta_class", "char_bldg_sf"], levels)
    dates = pd.DatetimeIndex(
        pd.to_datetime(["2019-01-02", "2019-03-04", "2020-05-06", "2020-07-08"])
    )
    return X, np.log([2e5, 1.5e5, 3e5, 2.5e5]), dates, levels


def test_inputs_digest_follows_the_content_of_every_input() -> None:
    X, y, dates, levels = _frame()
    base = P.inputs_digest(X, y, dates, levels)
    assert base == P.inputs_digest(X.copy(), y.copy(), dates.copy(), dict(levels))
    X2 = X.copy()
    X2.loc[1, "char_bldg_sf"] = 901.0
    assert P.inputs_digest(X2, y, dates, levels) != base  # a feature value
    y2 = y.copy()
    y2[0] += 1e-6
    assert P.inputs_digest(X, y2, dates, levels) != base  # the target
    assert P.inputs_digest(X, y, dates + pd.Timedelta(days=1), levels) != base  # the dates
    # the same values with another category order give LightGBM other codes
    reordered = {"meta_class": levels["meta_class"][::-1]}
    X3 = X.assign(meta_class=X["meta_class"].cat.reorder_categories(reordered["meta_class"]))
    assert P.inputs_digest(X3, y, dates, reordered) != base


def test_decile_cuts_and_assignment() -> None:
    cal = np.arange(1, 101, dtype=float)
    cuts = G.decile_cuts(cal)
    assert len(cuts) == 9
    groups = G.assign(cal, cuts)
    assert np.bincount(groups).tolist() == [10] * 10
    assert G.assign(np.array([-1e9, 1e9]), cuts).tolist() == [0, 9]
    with pytest.raises(ValueError):
        G.decile_cuts(np.array([1.0, np.nan] * 10))
