"""Robustness checks (spec section 8; PREREGISTRATION.md section 7 and Amendment 2): the
must-have checks R1, R2, R3, R4, R5, R8, R11 and R12, and with `--tier all` the optional R6, R9 and
R10 (R7 is not run; docs/decisions.md 117).

    uv run python scripts/05_robustness.py --fit              # R5 and R11 point models (about 8 minutes)
    uv run python scripts/05_robustness.py                    # every must-have check -> results/robustness/
    uv run python scripts/05_robustness.py --fit --tier all   # also the R6, R9 and R10 models
    uv run python scripts/05_robustness.py --tier all         # also R6, R9, R10 -> summary_optional.json

--fit fits the only new models the must-have checks need, with the frozen LightGBM settings:
- R5: arm A with a naive row-level random split of the window (20% calibration, then a row-level
  10% of the fitting portion for early stopping) drawn from the salt-free `doc_bucket`, so two
  sales of the same home can sit on both sides; one model per test year.
- R11: arms A and B with the 22 `acs5_*` columns as joined added to the 113 whitelisted features
  (same splits as the primary arms); two models per test year.
Models go to data/models/r5/ and data/models/r11/ (LightGBM text plus JSON sidecars; the R11 paths
contain "r11", which is how the whitelist test admits their acs5_* inputs), predictions to
data/robustness/ (git-ignored). A fit whose key matches a saved model is loaded instead.

With `--tier all`, --fit also fits the optional checks' models:
- R6: arm A refit on three other PIN-grouped calibration splits (calibration seeds 1-3: purpose
  `r6_seed<k>/arm_a_calibration/<t>` with the registered seed; arm A's own early-stopping draw);
  one model per seed and test year, in data/models/r6/.
- R9: arms A and B with `ihs_index_lag1` added: the IHS price index of the sale's census tract in
  the previous sale year (`ihs_lag`); two models per test year, in data/models/r9/.
- R10: arms A and B, the CQR quantile models and sigma-hat refit on every prior year of the file
  (window from 1 January 2017) instead of four years; the 2021 origin's window already starts in
  2017, so 2021 reuses the primary models. Models in data/models/r10/.

The default run reads data/predictions, data/intervals and the robustness predictions, rebuilds
the intervals of each variant with `build()` from scripts/03_intervals.py, and scores every variant
on the same test sales with one 500-replicate paired block bootstrap (R1 = H3 uses the primary
2,000-replicate draws, as H3 does). It writes results/robustness/<id>.json for each check and
results/robustness/summary.json, which says for each pre-registered conclusion whether it holds
under each must-have check; `--tier all` adds R6.json, R9.json, R10.json and
summary_optional.json (the must-have files are written exactly as without it).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

from avmcp.config import DATA_DIR, RESULTS_DIR, ROOT, cap_threads, load_config

cap_threads()

import numpy as np
import pandas as pd

from avmcp import bootstrap as B
from avmcp import data as D
from avmcp import features as F
from avmcp import point as P
from avmcp import readouts as R
from avmcp import splits as S


def _load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ROBUST_PRED_DIR = DATA_DIR / "robustness"
ROBUST_DIR = RESULTS_DIR / "robustness"
R5_MODEL_DIR = P.MODEL_DIR / "r5"
R11_MODEL_DIR = P.MODEL_DIR / "r11"
R6_MODEL_DIR = P.MODEL_DIR / "r6"
R9_MODEL_DIR = P.MODEL_DIR / "r9"
R10_MODEL_DIR = P.MODEL_DIR / "r10"
R6_SEEDS = (1, 2, 3)
IHS_LAG = "ihs_index_lag1"  # R9's derived input (the whitelist test admits it under data/models/r9)
IHS_NEIGHBOURS = 5
R10_MODELS = ("full_a", "full_b", "q05_b", "q95_b")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------- fits


def r5_masks(df: pd.DataFrame, o: P.Origin, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """R5: arm A's split drawn at row level (by `doc_bucket`) instead of by PIN. The shares are
    arm A's; the early-stopping subset is row-level too, so nothing in R5 is PIN-grouped."""
    a = cfg["protocol"]["arm_a"]
    seed, bits = int(cfg["seed"]), int(cfg["splits"]["bucket_bits"])
    win = P.window_mask(df, o)
    cal_side = S.in_split(
        df["doc_bucket"],
        float(a["calibration_pin_share"]),
        seed,
        f"r5_row_calibration/{o.test_year}",
        bits,
    )
    es_side = S.in_split(
        df["doc_bucket"],
        float(a["early_stopping_pin_share"]),
        seed,
        f"r5_row_early_stopping/{o.test_year}",
        bits,
    )
    fit = win & ~cal_side
    return {"fit": fit, "es": fit & es_side, "cal": win & cal_side}


def r6_purpose(o: P.Origin, k: int) -> str:
    """R6's calibration split for seed k: the registered seed with its own purpose string."""
    return f"r6_seed{k}/" + P.split_purpose("arm_a_calibration", o)


def r6_masks(df: pd.DataFrame, o: P.Origin, cfg: dict[str, Any], k: int) -> dict[str, np.ndarray]:
    """R6: arm A's PIN-grouped calibration split redrawn with calibration seed k (20% of homes, as
    in arm A); the early-stopping subset keeps arm A's own draw, so only the calibration split
    changes (and with it the fitting portion)."""
    a = cfg["protocol"]["arm_a"]
    seed, bits = int(cfg["seed"]), int(cfg["splits"]["bucket_bits"])
    win = P.window_mask(df, o)
    cal_side = S.in_split(
        df["pin_bucket"], float(a["calibration_pin_share"]), seed, r6_purpose(o, k), bits
    )
    es_side = S.in_split(
        df["pin_bucket"],
        float(a["early_stopping_pin_share"]),
        seed,
        P.split_purpose("arm_a_early_stopping", o),
        bits,
    )
    fit = win & ~cal_side
    return {"fit": fit, "es": fit & es_side, "cal": win & cal_side}


def ihs_lag(
    tract: pd.Series,
    sale_year: np.ndarray,
    index: pd.Series,
    xy: np.ndarray,
    neighbours: int = IHS_NEIGHBOURS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """R9's input: the one-year-lagged IHS price index of every row.

    The index (`other_ihs_avg_year_index`) is the sale year's value for an area that nests census
    tracts (DATA.md section 8), so the lag of a sale in year y is the median index over the file's
    rows in the same tract in year y-1 (the registered (tract, year) key). Census tracts were
    redrawn for 2020 sales, so some 2020 tracts have no 2019 rows: those rows (and any other row
    whose tract has no previous-year value) take the median index of the `neighbours` nearest
    previous-year sales by state-plane coordinates. The file's first sale year has no previous
    year and stays missing (LightGBM treats it as missing). Returns the lag and counts by sale year
    of how each row got it (aggregates only)."""
    from scipy.spatial import cKDTree

    year = np.asarray(sale_year, dtype=np.int64)
    v = pd.to_numeric(index).to_numpy(dtype=float, na_value=np.nan)
    tr = tract.astype("string").to_numpy(dtype=object, na_value=None)
    table = (
        pd.DataFrame({"tract": tr, "year": year, "v": v})
        .dropna()
        .groupby(["tract", "year"], sort=True)["v"]
        .median()
    )
    key = pd.MultiIndex.from_arrays([tr, year - 1], names=["tract", "year"])
    lag = table.reindex(key).to_numpy(dtype=float).copy()
    source = np.where(np.isnan(lag), "missing", "tract").astype(object)
    ok_xy = np.isfinite(xy).all(axis=1)
    for y in np.unique(year):
        need = np.isnan(lag) & (year == y) & ok_xy
        prev = (year == y - 1) & np.isfinite(v) & ok_xy
        if not need.any() or not prev.any():
            continue
        _, nn = cKDTree(xy[prev]).query(xy[need], k=neighbours)
        lag[need] = np.median(v[prev][nn], axis=1)
        source[need] = "neighbours"
    counts = (
        pd.DataFrame({"year": year, "source": source})
        .groupby(["year", "source"])
        .size()
        .unstack(fill_value=0)
    )
    stats = {
        str(int(y)): {c: int(counts.loc[y].get(c, 0)) for c in ("tract", "neighbours", "missing")}
        for y in counts.index
    }
    return lag, {
        "key": "(census tract, sale year - 1): median other_ihs_avg_year_index over the file's rows",
        "fallback": f"median over the {neighbours} nearest previous-year sales by coordinates",
        "rows_by_sale_year": stats,
    }


def r10_origin(o: P.Origin, first_day: pd.Timestamp) -> P.Origin:
    """R10: the training window starts on the file's first day (all prior years) instead of four
    years before the test year; every other date of the origin is unchanged."""
    return dataclasses.replace(o, window_start=pd.Timestamp(first_day))


def fit_variant(
    pm_script,
    data,
    o: P.Origin,
    *,
    name: str,
    arm: str,
    columns: list[str],
    X: pd.DataFrame,
    inputs: str,
    masks: dict[str, np.ndarray],
    model_dir: Path,
    split: str,
    extra_allowed: tuple[str, ...] = (),
    features: str | None = None,
):
    """Fit (or load) one robustness point model the way 02_point_models.py fits a primary one:
    early stopping, refit on the whole fitting portion, then the quality-adjusted trend index of
    its own fitting rows in the window's last 24 months."""
    cfg = data.cfg
    settings = P.load_frozen()["point_model"]
    params = P.lgb_params(settings, "regression", cfg)
    pm = cfg["point_model"]
    end = pm_script.arm_end(o, arm)
    key = P.fit_key(
        params,
        columns,
        masks["fit"],
        masks["es"],
        inputs=inputs,
        max_rounds=pm["max_rounds"],
        patience=pm["early_stopping_rounds"],
        es_freeze=str(o.b_es_fit_end.date()) if arm == "b" else None,
        target="log_price",
        trend=True,
        split=split,
    )
    path = model_dir / f"origin_{o.test_year}" / f"{name}.txt"
    cached = P.load_cached(path, key)
    if cached is not None:
        log(f"  {path.relative_to(P.MODEL_DIR)}: loaded ({cached[1]['best_iteration']} rounds)")
        return cached
    booster, info = P.fit_early_stopping_refit(
        X[columns],
        data.y,
        masks["fit"],
        masks["es"],
        params,
        pm["max_rounds"],
        pm["early_stopping_rounds"],
        es_view=pm_script.es_view_for(data, o, arm),
    )
    fit = masks["fit"]
    side: dict[str, Any] = {
        "key": key,
        "model": name,
        "origin": o.test_year,
        "arm": arm,
        "split": split,
        "features": features or ("full+acs5" if extra_allowed else "full"),
        "extra_allowed": list(extra_allowed),
        "objective": "regression",
        "params": params,
        "window_end": str(end.date()),
        "fit_dates": pm_script.date_range(data.dates, fit),
        "early_stopping_dates": pm_script.date_range(data.dates, masks["es"]),
        "rows_calibration": int(masks["cal"].sum()),
        **info,
        "trend": P.trend_index(
            lambda Z: P.predict(booster, Z, cfg["threads"]),
            X.loc[fit, columns],
            data.dates[fit],
            data.y[fit],
            end,
            data.end_value(end),
            int(pm["trend"]["window_months"]),
        ),
    }
    P.check_and_save(booster, path, side)
    log(f"  {path.relative_to(P.MODEL_DIR)}: {info['best_iteration']} rounds")
    return booster, side


def predict_variant(
    data, booster, side, X: pd.DataFrame, columns: list[str], rows: np.ndarray, o, arm, pm_script
):
    """Forward predictions (time frozen at the arm's window end) plus the model's own trend
    correction; zero correction for rows inside the window."""
    end = pm_script.arm_end(o, arm)
    raw = P.predict(
        booster, P.forward_view(X.loc[rows, columns], data.end_value(end)), data.cfg["threads"]
    )
    return raw, raw + P.trend_correction(data.dates[rows], end, side["trend"]["slope"])


def run_fit(cfg: dict[str, Any], years: list[int], tier: str = "must") -> None:
    pm_script = _load_script("point_models_script", "02_point_models.py")
    t0 = time.time()
    data = pm_script.Data(cfg)
    extra = D.load_sales(
        2026,
        columns=[
            "doc_bucket",
            "pin_id",
            *F.acs_columns(),
            "loc_census_tract_geoid",
            "other_ihs_avg_year_index",
        ],
    )
    if len(extra) != len(data.df):
        raise AssertionError("the interim file changed between reads")
    data.df["doc_bucket"] = extra["doc_bucket"].to_numpy()
    acs = F.acs_columns()
    full = P.model_columns("full")
    X11 = pd.concat(
        [data.X, pd.DataFrame({c: P._as_float(extra[c]) for c in acs}, index=data.X.index)], axis=1
    )
    inputs11 = P.inputs_digest(X11, data.y, data.dates, data.levels)
    log(f"loaded {len(data.df):,} rows in {time.time() - t0:.0f} s")
    ROBUST_PRED_DIR.mkdir(parents=True, exist_ok=True)
    for t in years:
        t1 = time.time()
        o = P.make_origin(t, cfg)
        test = P.test_mask(data.df, o)
        prim = pd.read_parquet(P.PRED_DIR / f"origin_{t}.parquet", columns=["row_id"])
        prim_rows = np.zeros(len(data.df), dtype=bool)
        prim_rows[prim["row_id"].to_numpy()] = True
        # a boolean mask keeps file order, which is the order of the primary predictions file
        if not np.array_equal(data.df["row_id"].to_numpy()[prim_rows], prim["row_id"].to_numpy()):
            raise AssertionError("data/predictions rows are not in file order")
        # R5: row-level arm A
        m5 = r5_masks(data.df, o, cfg)
        if np.any(m5["fit"] & m5["cal"]) or data.dates[m5["fit"] | m5["cal"]].max() >= pd.Timestamp(
            year=t, month=1, day=1
        ):
            raise AssertionError("R5 rows overlap or reach the test year")
        b5, s5 = fit_variant(
            pm_script,
            data,
            o,
            name="full_a",
            arm="a",
            columns=full,
            X=data.X,
            inputs=data.inputs,
            masks=m5,
            model_dir=R5_MODEL_DIR,
            split="row_level",
        )
        rows5 = m5["cal"] | test
        raw5, cor5 = predict_variant(data, b5, s5, data.X, full, rows5, o, "a", pm_script)
        # the leak R5 measures: calibration sales whose home also has a sale in the fitting
        # portion (salted PIN, used only for this count; never written)
        pin = extra["pin_id"].to_numpy()
        home_in_fit = np.isin(pin, pin[m5["fit"]])
        out5 = pd.DataFrame(
            {
                "row_id": data.df["row_id"].to_numpy()[rows5],
                "sale_date": data.dates[rows5],
                "validated": P.validated(data.df)[rows5],
                "y": data.y[rows5],
                "in_cal_r5": m5["cal"][rows5],
                "in_fit_r5": m5["fit"][rows5],
                "in_test": test[rows5],
                "home_in_fit_r5": home_in_fit[rows5],
                "r5_a_raw": raw5,
                "r5_a": cor5,
            }
        )
        out5.to_parquet(ROBUST_PRED_DIR / f"r5_origin_{t}.parquet", index=False)
        # R11: both arms with acs5_* added
        cols11 = full + acs
        out11 = pd.DataFrame({"row_id": prim["row_id"].to_numpy()})
        for arm in ("a", "b"):
            masks = P.arm_a_masks(data.df, o, cfg) if arm == "a" else P.arm_b_masks(data.df, o)
            b11, s11 = fit_variant(
                pm_script,
                data,
                o,
                name=f"full_{arm}",
                arm=arm,
                columns=cols11,
                X=X11,
                inputs=inputs11,
                masks=masks,
                model_dir=R11_MODEL_DIR,
                split="pin_grouped" if arm == "a" else "time_ordered",
                extra_allowed=tuple(acs),
            )
            raw, cor = predict_variant(data, b11, s11, X11, cols11, prim_rows, o, arm, pm_script)
            out11[f"r11_{arm}_raw"] = raw
            out11[f"r11_{arm}"] = cor
        out11.to_parquet(ROBUST_PRED_DIR / f"r11_origin_{t}.parquet", index=False)
        log(f"origin {t}: R5 and R11 models and predictions in {time.time() - t1:.0f} s")
    if tier == "all":
        run_fit_optional(pm_script, data, extra, cfg, years)


def run_fit_optional(pm_script, data, extra: pd.DataFrame, cfg: dict[str, Any], years) -> None:
    """The optional checks' models (R6, R9, R10), in the registered order with R7 skipped."""
    settings = P.load_frozen()["point_model"]
    full = P.model_columns("full")
    # R9's input: the one-year-lagged index (aggregate counts of how each row got it go to a
    # git-ignored sidecar that the evaluation copies into results/robustness/R9.json)
    xy = data.df[["loc_x_3435", "loc_y_3435"]].to_numpy(dtype=float)
    lag, lag_info = ihs_lag(
        extra["loc_census_tract_geoid"],
        data.df["sale_year"].to_numpy(),
        extra["other_ihs_avg_year_index"],
        xy,
    )
    (ROBUST_PRED_DIR / "r9_ihs_lag.json").write_text(json.dumps(lag_info, indent=1) + "\n")
    X9 = data.X.assign(**{IHS_LAG: lag})
    cols9 = [*full, IHS_LAG]
    inputs9 = P.inputs_digest(X9, data.y, data.dates, data.levels)
    first_day = pd.Timestamp(year=int(data.dates.min().year), month=1, day=1)
    for t in years:
        t1 = time.time()
        o = P.make_origin(t, cfg)
        test = P.test_mask(data.df, o)
        prim = pd.read_parquet(P.PRED_DIR / f"origin_{t}.parquet", columns=["row_id"])
        prim_rows = np.zeros(len(data.df), dtype=bool)
        prim_rows[prim["row_id"].to_numpy()] = True
        if not np.array_equal(data.df["row_id"].to_numpy()[prim_rows], prim["row_id"].to_numpy()):
            raise AssertionError("data/predictions rows are not in file order")
        pins = data.df["pin_bucket"].to_numpy()
        # R6: three other calibration splits of arm A
        for k in R6_SEEDS:
            m6 = r6_masks(data.df, o, cfg, k)
            if np.intersect1d(pins[m6["fit"]], pins[m6["cal"]]).size or data.dates[
                m6["fit"] | m6["cal"]
            ].max() >= pd.Timestamp(year=t, month=1, day=1):
                raise AssertionError("R6: a home on both sides, or rows in the test year")
            b6, s6 = fit_variant(
                pm_script,
                data,
                o,
                name=f"full_a_seed{k}",
                arm="a",
                columns=full,
                X=data.X,
                inputs=data.inputs,
                masks=m6,
                model_dir=R6_MODEL_DIR,
                split=f"pin_grouped_seed{k}",
            )
            rows6 = m6["cal"] | test
            raw6, cor6 = predict_variant(data, b6, s6, data.X, full, rows6, o, "a", pm_script)
            pd.DataFrame(
                {
                    "row_id": data.df["row_id"].to_numpy()[rows6],
                    "sale_date": data.dates[rows6],
                    "validated": P.validated(data.df)[rows6],
                    "y": data.y[rows6],
                    "in_cal_r6": m6["cal"][rows6],
                    "in_test": test[rows6],
                    "r6_a_raw": raw6,
                    "r6_a": cor6,
                }
            ).to_parquet(ROBUST_PRED_DIR / f"r6_seed{k}_origin_{t}.parquet", index=False)
        # R9: both arms with the lagged index added
        out9 = pd.DataFrame({"row_id": prim["row_id"].to_numpy()})
        for arm in ("a", "b"):
            masks = P.arm_a_masks(data.df, o, cfg) if arm == "a" else P.arm_b_masks(data.df, o)
            b9, s9 = fit_variant(
                pm_script,
                data,
                o,
                name=f"full_{arm}",
                arm=arm,
                columns=cols9,
                X=X9,
                inputs=inputs9,
                masks=masks,
                model_dir=R9_MODEL_DIR,
                split="pin_grouped" if arm == "a" else "time_ordered",
                extra_allowed=(IHS_LAG,),
                features="full+ihs_lag1",
            )
            raw, cor = predict_variant(data, b9, s9, X9, cols9, prim_rows, o, arm, pm_script)
            out9[f"r9_{arm}_raw"] = raw
            out9[f"r9_{arm}"] = cor
        out9.to_parquet(ROBUST_PRED_DIR / f"r9_origin_{t}.parquet", index=False)
        # R10: every model the interval methods use, refit on all prior years
        o10 = r10_origin(o, first_day)
        m10 = {"a": P.arm_a_masks(data.df, o10, cfg), "b": P.arm_b_masks(data.df, o10)}
        if o10 == o:
            # the file starts four years before this test year: R10's window is the primary one
            prim_m = {"a": P.arm_a_masks(data.df, o, cfg), "b": P.arm_b_masks(data.df, o)}
            if not all(np.array_equal(m10[a][kk], prim_m[a][kk]) for a in m10 for kk in m10[a]):
                raise AssertionError("R10's window equals the primary one but its rows differ")
            log(f"origin {t}: R10 window = the primary window (the primary models are R10's)")
        else:
            pm_script.check_origin(data, o10, m10, test)
            models = {
                name: pm_script.fit_point_like(
                    data,
                    o10,
                    name,
                    settings,
                    m10,
                    trend=pm_script.MODEL_SPECS[name][2] == "regression",
                    model_dir=R10_MODEL_DIR,
                )
                for name in R10_MODELS
            }
            models["sigma_b"] = pm_script.fit_sigma(
                data,
                o10,
                settings,
                m10,
                models["full_b"][1]["best_iteration"],
                model_dir=R10_MODEL_DIR,
            )
            pm_script.write_predictions(
                data, o10, m10, models, path=ROBUST_PRED_DIR / f"r10_origin_{t}.parquet"
            )
        log(f"origin {t}: R6, R9 and R10 models and predictions in {time.time() - t1:.0f} s")


# ---------------------------------------------------------------------------- evaluation

CHECK_GROUPINGS = [
    "decile|validated",
    "decile|all",
    "decile_x_flag|all",
    "decile_x_repeat|validated",
    "decile_x_any|validated",
]
R4_METHODS = ("scp_a", "scp_b", "mcp_dec", "tcp", "aci_dec")
CHECK_TEXT = {
    "R1": "validated-only vs all test sales, with the flag-type decomposition (= H3)",
    "R2": "trend correction off for every prediction (point, quantile)",
    "R3": "basic 25-feature point models instead of the full 113-feature models (Amendment 2: a "
    "comparison of two feature sets, not of a weak and a strong model)",
    "R4": "nominal 80% and 95% instead of 90%",
    "R5": "arm A with a naive row-level random split instead of the PIN-grouped split",
    "R8": "single-family and townhome classes vs small multi-unit classes (211, 212), same models",
    "R11": "the 22 acs5_* columns, as joined by sale year (look-ahead), added to both arms' point "
    "models",
    "R12": "2025 scored under the final, human-reviewed flag instead of the algorithmic flag",
    "R6": "arm A refit on three other PIN-grouped random calibration splits (calibration seeds "
    "1-3), so SCP-A and TCP (the methods that use arm A) and H4's memorization groups change",
    "R9": "a one-year-lagged IHS price index (the sale's census tract, previous sale year) added "
    "to both arms' point models",
    "R10": "every model the interval methods use (both arms' point models, the CQR quantile models "
    "and sigma-hat) refit on all prior years of the file (window from January 2017) instead of "
    "four years",
}
ARM_A = ("scp_a", "tcp")
R10_RENAME = {
    "full_a": "r10_a",
    "full_a_raw": "r10_a_raw",
    "full_b": "r10_b",
    "full_b_raw": "r10_b_raw",
    "q05_b": "r10_q05",
    "q05_b_raw": "r10_q05_raw",
    "q95_b": "r10_q95",
    "q95_b_raw": "r10_q95_raw",
    "sigma_b": "r10_sigma",
}
NOT_RUN = [
    {
        "item": "R7",
        "what": "the whole pipeline re-run on the assessment-year 2025 file",
        "reason": "about half a day of compute by the build plan; Day 6 ran only the optional "
        "checks that each take under an hour (docs/decisions.md 117)",
    },
    {
        "item": "CQR-B in R4",
        "what": "CQR-B at 80% and 95% nominal",
        "reason": "it needs new quantile models; registered as 'if time allows'",
    },
    {
        "item": "MCP-twp, WCP-oracle and CC",
        "what": "Mondrian by township, an optional method, and the stretch methods: weighted "
        "conformal with an oracle of which homes sell, and conditional conformal",
        "reason": "the build plan takes up stretch methods only once everything else is done, "
        "and Day 6 went to the optional checks under an hour each, the fresh-clone reproduction "
        "and the final review; MCP-twp was not built on Day 3 (docs/decisions.md 117)",
    },
]


def swap_bounds(
    E0: pd.DataFrame, frames: dict[int, pd.DataFrame], methods: tuple[str, ...]
) -> pd.DataFrame:
    """The primary evaluation frame (same sales, groups and blocks) with a variant's centres and
    bounds; the rows must match one for one."""
    V = pd.concat([frames[t] for t in sorted(frames)], ignore_index=True)
    if len(V) != len(E0) or not np.allclose(V["y"].to_numpy(), E0["y"].to_numpy()):
        raise AssertionError("a variant's test rows differ from the primary run's")
    keep = [c for c in E0.columns if not c.endswith(("_lo", "_hi"))]
    E = E0[keep].copy()
    E.attrs = dict(E0.attrs)
    E["center_a"], E["center_b"] = V["center_a"].to_numpy(), V["center_b"].to_numpy()
    for m in methods:
        E[f"{m}_lo"], E[f"{m}_hi"] = V[f"{m}_lo"].to_numpy(), V[f"{m}_hi"].to_numpy()
    return E


POOLED_KEYS = ("overall", "bottom_decile", "top_decile", "gap_top_minus_bottom")


def summarize_variant(
    ev,
    E: pd.DataFrame,
    methods,
    boot,
    alpha: float,
    periods,
    years,
    k: int,
    min_n: int,
    base=None,
    boot_c=None,
    base_c=None,
) -> dict[str, Any]:
    """Per method: overall, bottom, top, gap (with CIs), worst decile-year, median relative width;
    with `base` (the primary run's statistics on the same draws), the paired changes. With
    `boot_c` (neighbourhood x year blocks; `base_c` the primary run's statistics on them), the
    ratio of the coarse interval's width to the reported one for the pooled levels and changes
    (fix3; the robustness readouts report the neighbourhood x month intervals)."""
    groupings = R.make_groupings(E, CHECK_GROUPINGS, k)
    out: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    stats_c: dict[str, Any] = {}
    v = E["validated"].to_numpy(dtype=bool)
    for m in methods:
        sc = R.Scores(E, m, boot, groupings, alpha)
        st = ev.decile_stats(sc, "validated", periods, k)
        w = R.worst_cell(sc, "decile|validated", [str(t) for t in years], min_n)
        rel = sc.ind["rel_width"]
        rec: dict[str, Any] = {
            "label": R.METHOD_LABELS[m],
            "pooled": {
                key: ev.sj(st["pooled"][key])
                for key in ("overall", "bottom_decile", "top_decile", "gap_top_minus_bottom")
            },
            "yearly_bottom_decile": {p: ev.sj(st[p]["bottom_decile"]) for p in periods[:-1]},
            "yearly_overall": {p: ev.sj(st[p]["overall"]) for p in periods[:-1]},
            "worst_decile_year": {kk: x for kk, x in w.items() if not kk.startswith("_")},
            "median_rel_width": float(np.median(rel[v])),
            "bottom_decile_median_rel_width": float(
                np.median(rel[v & (E["decile"].to_numpy() == 0)])
            ),
        }
        h3 = ev.h3_for(sc, ["pooled"], k)["pooled"]["bottom_decile"]
        rec["h3_bottom_decile_change_all_minus_validated"] = h3["change_all"]
        h4 = ev.h4_for(sc, "validated", ["pooled"], k)["validated_sale_in_window"]["pooled"]
        rec["h4_above_contrast_repeat_minus_other"] = h4["above_contrast_repeat_minus_other"]
        if base is not None and m in base:
            rec["change_vs_primary"] = {
                key: ev.sj(st["pooled"][key] - base[m]["pooled"][key])
                for key in ("overall", "bottom_decile", "top_decile", "gap_top_minus_bottom")
            }
        if boot_c is not None:
            sc_c = R.Scores(
                E, m, boot_c, [g for g in groupings if g.name == "decile|validated"], alpha
            )
            st_c = ev.decile_stats(sc_c, "validated", ["pooled"], k)
            stats_c[m] = st_c
            ratios: dict[str, Any] = {
                "levels": {
                    key: ev.width_ratio(
                        B.percentile_ci(st["pooled"][key].reps),
                        B.percentile_ci(st_c["pooled"][key].reps),
                    )
                    for key in POOLED_KEYS
                }
            }
            if base_c is not None and m in base_c and base is not None and m in base:
                ratios["changes"] = {
                    key: ev.width_ratio(
                        B.percentile_ci((st["pooled"][key] - base[m]["pooled"][key]).reps),
                        B.percentile_ci((st_c["pooled"][key] - base_c[m]["pooled"][key]).reps),
                    )
                    for key in POOLED_KEYS
                }
            rec["coarse_block_width_ratio"] = ratios
            del sc_c
        out[m] = rec
        stats[m] = st
    return {"methods": out, "_stats": stats, "_stats_c": stats_c}


def conclusions(res: dict[str, Any], threshold: float, h1_threshold: float) -> dict[str, Any]:
    """The pre-registered conclusions re-read on one variant's numbers (SCP-A for H1, H3 and H4;
    every built method for H2)."""
    ms = res["methods"]
    out: dict[str, Any] = {}
    if "scp_a" in ms:
        a = ms["scp_a"]
        d = R.h1_decision(
            a["pooled"]["bottom_decile"]["estimate"],
            a["pooled"]["gap_top_minus_bottom"]["ci"],
            h1_threshold,
        )
        out["H1"] = {
            "holds": d["supported"],
            "bottom_decile": a["pooled"]["bottom_decile"],
            "gap": a["pooled"]["gap_top_minus_bottom"],
        }
        ch = a["h3_bottom_decile_change_all_minus_validated"]
        out["H3"] = {"holds": bool(ch["ci"][1] < 0), "bottom_decile_change": ch}
        c4 = a["h4_above_contrast_repeat_minus_other"]
        out["H4"] = {"holds": R.h4_decision(c4["ci"]), "contrast": c4}
    eligible = [m for m in ms if m in R.METHOD_LABELS]
    if len(eligible) >= 6:
        cands = [
            {
                "method": m,
                "worst": ms[m]["worst_decile_year"]["estimate"],
                "width": ms[m]["median_rel_width"],
            }
            for m in eligible
        ]
        win = R.h2_select(cands, threshold)
        best = max(cands, key=lambda c: (c["worst"], -c["width"]))
        out["H2"] = {
            "holds": win is None,
            "winner": win["method"] if win else None,
            "highest_worst_decile_year": {"method": best["method"], "estimate": best["worst"]},
        }
    return out


def arm_a_variant_frame(var: pd.DataFrame, pr: pd.DataFrame, cal_col: str) -> pd.DataFrame:
    """build()'s input for a variant of arm A (R5, R6): the variant's calibration and test rows
    with its own calibration flag (`cal_col`) and prediction, the primary arm B columns merged in,
    and the primary arm B calibration rows the variant lacks (their variant columns False or
    missing), in file order."""
    prim_cols = ["row_id", "in_cal_b", "full_b", "q05_b", "q95_b", "sigma_b"]
    fr = var.merge(pr[prim_cols], on="row_id", how="left")
    fr["in_cal_b"] = fr["in_cal_b"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    cal_b_rows = pr[pr["in_cal_b"] & ~pr["row_id"].isin(var["row_id"])]
    fill = {
        c: (False if var[c].dtype == bool else np.nan)
        for c in var.columns
        if c not in cal_b_rows.columns
    }
    fr = pd.concat([fr, cal_b_rows.assign(**fill)[fr.columns]], ignore_index=True)
    fr = fr.sort_values("row_id", kind="stable").reset_index(drop=True)
    fr["in_cal_a"] = fr[cal_col].astype(bool)
    fr["in_cal_b"] = fr["in_cal_b"].astype(bool)
    return fr


def memo_codes(
    E: pd.DataFrame, rid: np.ndarray, context: pd.DataFrame, cfg: dict[str, Any], purpose_of
) -> np.ndarray:
    """H4's memorization groups for one arm-A split (0 = not a repeat sale; 1 = repeat sale whose
    home is in arm A's fitting portion; 2 = in its calibration portion), the split named by
    `purpose_of(origin)`; as in avmcp.readouts.build_eval_frame."""
    seed, bits = int(cfg["seed"]), int(cfg["splits"]["bucket_bits"])
    share = float(cfg["protocol"]["arm_a"]["calibration_pin_share"])
    buckets = context["pin_bucket"].to_numpy()[rid]
    years = E["year"].to_numpy()
    repeat = E["repeat"].to_numpy(dtype=bool)
    out = np.zeros(len(E), dtype=np.int64)
    for t in np.unique(years):
        sel = years == t
        cal = S.in_split(buckets[sel], share, seed, purpose_of(P.make_origin(int(t), cfg)), bits)
        out[sel] = np.where(~repeat[sel], 0, np.where(cal, 2, 1))
    return out


def memorization_reading(ev, E: pd.DataFrame, boot, alpha: float, k: int, margin: float):
    """H4's memorization check for SCP-A on the robustness draws (neighbourhood x month blocks):
    the cheapest decile's above shares by arm A portion and the registered decision."""
    sc = R.Scores(E, "scp_a", boot, R.make_groupings(E, ["decile_x_memo|validated"], k), alpha)
    b = ev.memorization(sc, "validated", k)["bottom_decile"]
    return {
        "bottom_decile": b,
        "decision": R.memorization_decision(
            b["above_difference_fitting_minus_calibration"]["ci"], margin
        ),
    }


def point_accuracy(
    preds: dict[int, pd.DataFrame], frame_of, cols: dict[str, str], years: list[int]
) -> dict[str, Any]:
    """Next-year RMSE of log price on validated test sales: a variant's trend-corrected point
    predictions against the primary ones, pooled over the test years and by year."""
    parts = []
    for t in years:
        fr, pr = frame_of(t), preds[t]
        te = fr[fr["in_test"].to_numpy(dtype=bool) & fr["validated"].to_numpy(dtype=bool)]
        pt = pr[pr["in_test"].to_numpy(dtype=bool) & pr["validated"].to_numpy(dtype=bool)]
        if not np.array_equal(te["row_id"].to_numpy(), pt["row_id"].to_numpy()):
            raise AssertionError("a variant's validated test rows differ from the primary run's")
        parts.append(
            pd.DataFrame(
                {
                    "year": t,
                    "y": te["y"].to_numpy(),
                    "variant_a": te[cols["a"]].to_numpy(),
                    "variant_b": te[cols["b"]].to_numpy(),
                    "primary_a": pt["full_a"].to_numpy(),
                    "primary_b": pt["full_b"].to_numpy(),
                }
            )
        )
    allp = pd.concat(parts, ignore_index=True)

    def rmse(f: pd.DataFrame) -> dict[str, float]:
        return {
            c: float(np.sqrt(np.mean((f["y"] - f[c]) ** 2)))
            for c in ("variant_a", "primary_a", "variant_b", "primary_b")
        }

    return {
        "note": "Next-year RMSE of log price on validated test sales, trend-corrected predictions.",
        "pooled": {"n": int(len(allp)), **rmse(allp)},
        "by_year": {str(t): {"n": int(len(f)), **rmse(f)} for t, f in allp.groupby("year")},
    }


def index_revisions() -> dict[str, Any]:
    """How the IHS index of the same tract and sale year differs between the two file vintages
    (2026 minus 2025 file; sale years in both): a check on R9, whose lagged values come from the
    2026 file and so include any later revision of an earlier year's index. Aggregates only."""
    cols = ["sale_year", "loc_census_tract_geoid", "other_ihs_avg_year_index"]
    med = {}
    for vintage in (2025, 2026):
        f = D.load_sales(vintage, columns=cols).dropna()
        f["tract"] = f["loc_census_tract_geoid"].astype("string")
        med[vintage] = f.groupby(["sale_year", "tract"])["other_ihs_avg_year_index"].median()
    j = pd.concat([med[2025].rename("v2025"), med[2026].rename("v2026")], axis=1, join="inner")
    j["d"] = j["v2026"] - j["v2025"]
    out = {}
    for y, g in j.groupby(level=0):
        out[str(int(y))] = {
            "tract_years": int(len(g)),
            "median_index_2026_file": float(g["v2026"].median()),
            "median_difference_2026_minus_2025_file": float(g["d"].median()),
            "median_abs_difference": float(g["d"].abs().median()),
            "share_identical": float((g["d"].abs() < 1e-9).mean()),
        }
    return {
        "note": "Median over census tracts of other_ihs_avg_year_index in the 2026 file minus the "
        "2025 file, for the same tract and sale year (both files' filtered rows). A difference "
        "means the index for that year was revised between the two releases.",
        "by_sale_year": out,
    }


def new_tracts() -> dict[str, Any]:
    """Per sale year, the census tract IDs of the filtered sample that no sale of the previous
    year has, and the sales on them: why R9's (tract, previous year) key misses more often in
    some years. Aggregates only."""
    f = D.load_sales(2026, columns=["sale_year", "loc_census_tract_geoid"])
    year = f["sale_year"].to_numpy()
    tract = f["loc_census_tract_geoid"].astype("string")
    out = {}
    for y in sorted(set(year.tolist()))[1:]:
        prev = set(tract[year == y - 1].dropna())
        cur = tract[year == y].dropna()
        new = set(cur) - prev
        out[str(int(y))] = {
            "tract_ids": int(cur.nunique()),
            "ids_not_in_previous_year": int(len(new)),
            "sales_on_them": int(cur.isin(new).sum()),
        }
    return {
        "note": "Census tract IDs (loc_census_tract_geoid) of each sale year's filtered sales that "
        "do not occur among the previous year's sales, and how many sales they carry.",
        "by_sale_year": out,
    }


def run_robust(cfg: dict[str, Any], tier: str) -> None:
    if tier not in ("must", "all"):
        raise SystemExit(f"unknown tier {tier!r}")
    t0 = time.time()
    ev = _load_script("evaluate_script", "04_evaluate.py")
    iv = _load_script("intervals_script", "03_intervals.py")
    alpha = float(cfg["alpha"])
    k = int(cfg["groups"]["price_deciles"])
    min_n = int(cfg["groups"]["min_test_sales_for_worst_group"])
    threshold = float(cfg["groups"]["h2_threshold"])
    h1_thr = float(cfg["decision_rules"]["h1_bottom_decile_material_below"])
    r11_material = float(cfg["decision_rules"]["r11_material_change"])
    seed = int(cfg["seed"])
    frozen = P.load_frozen()["conformal"]
    gamma, rho = frozen["aci_gamma"], frozen["tcp_rho"]
    years = [int(t) for t in cfg["protocol"]["test_years"]]
    periods = [str(t) for t in years] + ["pooled"]
    methods = iv.MUST + iv.NEXT
    preds = {t: pd.read_parquet(P.PRED_DIR / f"origin_{t}.parquet") for t in years}
    intervals = {t: pd.read_parquet(ev.INTERVAL_DIR / f"origin_{t}.parquet") for t in years}
    context = R.load_context()
    E0 = R.build_eval_frame(intervals, context, cfg, preds)
    boot = ev.make_boot(
        E0,
        "block_nm",
        int(cfg["bootstrap"]["replicates_robustness"]),
        seed,
        "robustness/nbhd_month",
    )
    boot_h3 = ev.make_boot(
        E0, "block_nm", int(cfg["bootstrap"]["replicates_primary"]), seed, "test/nbhd_month"
    )
    boot_c = ev.make_boot(
        E0,
        "block_ny",
        int(cfg["bootstrap"]["replicates_robustness"]),
        seed,
        "robustness/nbhd_year",
    )
    log(f"primary frame {len(E0):,} rows; draws ready")
    common = {
        "written_by": "scripts/05_robustness.py",
        "alpha": alpha,
        "test_years": years,
        "replicates": boot.replicates,
        "block": "neighbourhood x sale month within test year (paired with the primary run: same draws)",
        "frozen": {"aci_gamma": gamma, "tcp_rho": rho},
    }
    base = summarize_variant(ev, E0, methods, boot, alpha, periods, years, k, min_n, boot_c=boot_c)
    base_stats = base["_stats"]
    base_stats_c = base["_stats_c"]
    base_concl = conclusions(base, threshold, h1_thr)
    results: dict[str, Any] = {}

    def save(cid: str, obj: dict[str, Any]) -> None:
        results[cid] = obj
        ev.write_json(
            f"robustness/{cid}.json", {"check": cid, "what": CHECK_TEXT[cid], **common, **obj}
        )

    def variant(
        cid: str, columns: dict[str, str], frames_from=None, note: str = ""
    ) -> pd.DataFrame:
        frames = {}
        for t in years:
            pr = preds[t] if frames_from is None else frames_from(t)
            frames[t] = iv.build(pr, t, cfg, methods, alpha, gamma=gamma, rho=rho, columns=columns)[
                0
            ]
        E = swap_bounds(E0, frames, methods)
        res = summarize_variant(
            ev,
            E,
            methods,
            boot,
            alpha,
            periods,
            years,
            k,
            min_n,
            base_stats,
            boot_c=boot_c,
            base_c=base_stats_c,
        )
        concl = conclusions(res, threshold, h1_thr)
        same = [
            m
            for m in methods
            if np.array_equal(E[f"{m}_lo"].to_numpy(), E0[f"{m}_lo"].to_numpy())
            and np.array_equal(E[f"{m}_hi"].to_numpy(), E0[f"{m}_hi"].to_numpy())
        ]
        save(
            cid,
            {
                "columns": columns,
                "note": note,
                "unchanged_by_construction": same,
                "methods": res["methods"],
                "conclusions": concl,
                "primary_conclusions": base_concl,
            },
        )
        return E

    # R1 (= H3), on the primary 2,000-replicate draws
    groupings = R.make_groupings(
        E0,
        [
            "decile|validated",
            "decile|all",
            "decile_x_flag|all",
            "decile_x_repeat|all",
            "decile_x_any|all",
            "decile_x_any|validated",
            "decile_x_repeat|validated",
        ],
        k,
    )
    r1: dict[str, Any] = {}
    for m in methods:
        sc = R.Scores(E0, m, boot_h3, groupings, alpha)
        h3 = ev.h3_for(sc, periods, k)
        st_all = ev.decile_stats(sc, "all", periods, k)
        r1[m] = {
            "label": R.METHOD_LABELS[m],
            "h3": {
                p: {
                    sc_: {kk: x for kk, x in v.items() if not kk.startswith("_")}
                    for sc_, v in rec.items()
                }
                for p, rec in h3.items()
            },
            "all_sales": {
                key: ev.sj(st_all["pooled"][key])
                for key in ("overall", "bottom_decile", "top_decile", "gap_top_minus_bottom")
            },
            "all_sales_worst_decile_year": {
                kk: x
                for kk, x in R.worst_cell(sc, "decile|all", periods[:-1], min_n).items()
                if not kk.startswith("_")
            },
            "all_sales_h4_above_contrast": ev.h4_for(sc, "all", ["pooled"], k)[
                "validated_sale_in_window"
            ]["pooled"]["above_contrast_repeat_minus_other"],
            "median_rel_width_all": float(np.median(sc.ind["rel_width"])),
        }
    all_res = {
        "methods": {
            m: {
                "pooled": r1[m]["all_sales"],
                "worst_decile_year": r1[m]["all_sales_worst_decile_year"],
                "median_rel_width": r1[m]["median_rel_width_all"],
                "h3_bottom_decile_change_all_minus_validated": r1[m]["h3"]["pooled"][
                    "bottom_decile"
                ]["change_all"],
                "h4_above_contrast_repeat_minus_other": r1[m]["all_sales_h4_above_contrast"],
            }
            for m in methods
        }
    }
    r1_concl = conclusions(all_res, threshold, h1_thr)
    r1_concl.pop("H3", None)  # R1 is H3 itself
    save(
        "R1",
        {
            "replicates": boot_h3.replicates,
            "note": "Uses the primary 2,000-replicate draws, so its numbers equal H3's in results/headline.json. Conclusions re-read on all test sales.",
            "methods": r1,
            "conclusions": r1_concl,
            "primary_conclusions": base_concl,
        },
    )
    log("R1 done")

    variant(
        "R2",
        iv.R2_COLUMNS,
        note="Every point and quantile prediction without the trend correction (sigma-hat never had one). Deciles stay the primary reference.",
    )
    log("R2 done")
    variant(
        "R3",
        iv.R3_COLUMNS,
        note="Only the point predictions change: CQR-B and MCQR-dec use the full quantile models and NCP-B the full sigma-hat, so CQR-B and MCQR-dec equal the primary run.",
    )
    pm = json.loads((RESULTS_DIR / "point_metrics.json").read_text())["pooled_2021_2025"]
    a3 = results["R3"]["methods"]["scp_a"]["pooled"]["gap_top_minus_bottom"]["estimate"]
    a0 = base["methods"]["scp_a"]["pooled"]["gap_top_minus_bottom"]["estimate"]
    results["R3"]["registered_rule"] = {
        "rule": "the full model closes most of the gap if its SCP-A gap is less than half the basic model's (read per Amendment 2 as the sensitivity of the gap to the feature set)",
        "full_model_gap": a0,
        "basic_model_gap": a3,
        "full_gap_below_half_of_basic": bool(a0 < 0.5 * a3),
        "point_accuracy_rmse_log_validated": {
            kk: pm[kk]["validated"]["rmse_log"] for kk in ("full_a", "basic_a", "full_b", "basic_b")
        },
    }
    ev.write_json(
        "robustness/R3.json", {"check": "R3", "what": CHECK_TEXT["R3"], **common, **results["R3"]}
    )
    log("R3 done")

    # R11: ACS features as joined, both arms refit
    def r11_frame(t: int) -> pd.DataFrame:
        extra = pd.read_parquet(ROBUST_PRED_DIR / f"r11_origin_{t}.parquet")
        if not np.array_equal(extra["row_id"].to_numpy(), preds[t]["row_id"].to_numpy()):
            raise AssertionError("R11 predictions do not line up with data/predictions")
        return preds[t].assign(**{c: extra[c].to_numpy() for c in extra.columns if c != "row_id"})

    variant(
        "R11",
        iv.variant_columns(a="r11_a", b="r11_b"),
        frames_from=r11_frame,
        note="Both arms' point models refit with the acs5_* columns; CQR-B and MCQR-dec keep the full quantile models, NCP-B the full sigma-hat.",
    )
    flags = {}
    for m, rec in results["R11"]["methods"].items():
        ch = rec["change_vs_primary"]
        flags[m] = {
            "overall_change": ch["overall"]["estimate"],
            "bottom_decile_change": ch["bottom_decile"]["estimate"],
            "moves_more_than_1_point": bool(
                abs(ch["overall"]["estimate"]) > r11_material
                or abs(ch["bottom_decile"]["estimate"]) > r11_material
            ),
            "refit": m not in results["R11"]["unchanged_by_construction"],
        }
    results["R11"]["registered_rule"] = {
        "rule": "if pooled or bottom-decile coverage moves by more than 1 point, say so",
        "by_method": flags,
        "scope": "R11 refits the point models only; methods in unchanged_by_construction keep "
        "the primary quantile models and cannot move",
    }
    ev.write_json(
        "robustness/R11.json",
        {"check": "R11", "what": CHECK_TEXT["R11"], **common, **results["R11"]},
    )
    log("R11 done")

    # R4: other nominal levels (methods that need no new model)
    r4: dict[str, Any] = {}
    for level in [float(x) for x in cfg["robustness_levels"]]:
        a_lvl = round(1.0 - level, 10)
        frames = {
            t: iv.build(preds[t], t, cfg, R4_METHODS, a_lvl, gamma=gamma, rho=rho)[0] for t in years
        }
        E = swap_bounds(E0, frames, R4_METHODS)
        res = summarize_variant(
            ev, E, R4_METHODS, boot, a_lvl, periods, years, k, min_n, boot_c=boot_c
        )
        for rec in res["methods"].values():
            gap = rec["pooled"]["gap_top_minus_bottom"]
            rec["gap_persists"] = bool(gap["ci"][0] > 0)
        r4[f"{level:.2f}"] = {"alpha": a_lvl, "methods": res["methods"]}
    save(
        "R4",
        {
            "levels": r4,
            "note": "CQR-B is not included: it would need new quantile models (registered: if time allows). 'gap_persists' = the top-minus-bottom gap's CI lies above zero, as at 90%. ACI-dec keeps the gamma chosen at 90%.",
            "primary_conclusions": base_concl,
            "conclusions": {
                f"H1 gap at {lv}": {
                    "holds": r4[lv]["methods"]["scp_a"]["gap_persists"],
                    "gap": r4[lv]["methods"]["scp_a"]["pooled"]["gap_top_minus_bottom"],
                    "bottom_decile": r4[lv]["methods"]["scp_a"]["pooled"]["bottom_decile"],
                }
                for lv in r4
            },
        },
    )
    log("R4 done")

    # R5: row-level arm A
    frames, q5, leak = {}, {}, {}
    for t in years:
        r5 = pd.read_parquet(ROBUST_PRED_DIR / f"r5_origin_{t}.parquet")
        fr = arm_a_variant_frame(r5, preds[t], "in_cal_r5")
        f5, meta = iv.build(
            fr,
            t,
            cfg,
            ("scp_a", "tcp"),
            alpha,
            gamma=gamma,
            rho=rho,
            columns=iv.variant_columns(a="r5_a"),
        )
        frames[t] = f5
        q5[str(t)] = {
            "scp_a_q": meta["methods"]["scp_a"]["q"],
            "tcp_q": meta["methods"]["tcp"]["q"],
            "n_cal": meta["n_cal_a"],
        }
        cal = r5[r5["in_cal_r5"]]
        res_abs = np.abs(cal["y"] - cal["r5_a"]).to_numpy()
        hif = cal["home_in_fit_r5"].to_numpy(dtype=bool)
        leak[str(t)] = {
            "calibration_sales": int(len(cal)),
            "share_with_same_home_in_fitting_portion": float(hif.mean()),
            "median_abs_residual_same_home_in_fit": float(np.median(res_abs[hif])),
            "median_abs_residual_other": float(np.median(res_abs[~hif])),
        }
    E5 = swap_bounds(E0, frames, ("scp_a", "tcp"))
    res5 = summarize_variant(
        ev,
        E5,
        ("scp_a", "tcp"),
        boot,
        alpha,
        periods,
        years,
        k,
        min_n,
        base_stats,
        boot_c=boot_c,
        base_c=base_stats_c,
    )
    # R5 changes SCP-A and TCP only; H2 is re-read on the primary methods with these two swapped
    res5_all = {"methods": {**base["methods"], **res5["methods"]}}
    for t in years:
        q5[str(t)]["primary_scp_a_q"] = json.loads((RESULTS_DIR / "intervals.json").read_text())[
            "origins"
        ][str(t)]["methods"]["scp_a"]["q"]
    save(
        "R5",
        {
            "methods": res5["methods"],
            "quantiles": q5,
            "leak": leak,
            "conclusions": conclusions(res5_all, threshold, h1_thr),
            "primary_conclusions": base_concl,
            "note": "Only SCP-A and TCP use arm A. Arm B, the deciles and the test sales are unchanged. H1, H3 and H4 are re-read on R5's SCP-A; H2 on the primary methods with R5's SCP-A and TCP in place of the primary ones (fix3: before, R5 re-read H1 and H4 only).",
        },
    )
    log("R5 done")

    # R8: class groups, same models
    g8 = R.make_groupings(E0, ["decile_x_class|validated"], k)
    r8: dict[str, Any] = {}
    n_cls = len(R.CLASS_GROUPS)
    for m in methods:
        sc = R.Scores(E0, m, boot, g8, alpha)
        rec = {}
        for ci_, cname in enumerate(R.CLASS_GROUPS):

            def lab(d: int, ci_: int = ci_) -> list[int]:
                return [d * n_cls + ci_]

            g = "decile_x_class|validated"
            bottom = sc.rate(g, "pooled", lab(0))
            top = sc.rate(g, "pooled", lab(k - 1))
            allc = sc.rate(g, "pooled", [d * n_cls + ci_ for d in range(k)])
            rec[cname] = {
                "n": sc.n(g, "pooled", [d * n_cls + ci_ for d in range(k)]),
                "overall": ev.sj(allc),
                "bottom_decile": ev.sj(bottom),
                "top_decile": ev.sj(top),
                "gap_top_minus_bottom": ev.sj(top - bottom),
                "n_bottom_decile": sc.n(g, "pooled", lab(0)),
                "n_top_decile": sc.n(g, "pooled", lab(k - 1)),
                "by_decile": [
                    {"decile": d + 1, **R.cell_json(sc, g, "pooled", d * n_cls + ci_)}
                    for d in range(k)
                ],
            }
        r8[m] = rec
    concl8 = {}
    for cname in R.CLASS_GROUPS:
        a = r8["scp_a"][cname]
        d = R.h1_decision(a["bottom_decile"]["estimate"], a["gap_top_minus_bottom"]["ci"], h1_thr)
        concl8[f"H1 within {cname}"] = {
            "holds": d["supported"],
            "bottom_decile": a["bottom_decile"],
            "gap": a["gap_top_minus_bottom"],
        }
    save("R8", {"methods": r8, "conclusions": concl8, "primary_conclusions": base_concl})
    log("R8 done")

    # R12: 2025 under the final flag
    g12 = R.make_groupings(E0, ["decile_x_final|all"], k)
    r12 = {}
    for m in methods:
        sc = R.Scores(E0, m, boot, g12, alpha)
        r12[m] = {
            "label": R.METHOD_LABELS[m],
            **{kk: v for kk, v in ev.h3_final_2025(sc, k).items()},
        }
        if m == "scp_a":
            g = "decile_x_final|all"
            bot = sc.rate(g, "2025", [0, 2])
            top = sc.rate(g, "2025", [(k - 1) * 4, (k - 1) * 4 + 2])
            d12 = R.h1_decision(bot.point, list(B.percentile_ci((top - bot).reps)), h1_thr)
    save(
        "R12",
        {
            "methods": r12,
            "conclusions": {"H1 in 2025 under the final flag": {"holds": d12["supported"], **d12}},
            "primary_conclusions": base_concl,
            "note": "Same intervals and the same ACI path (ACI learned from algorithm-validated sales); only the 2025 evaluation sample changes.",
        },
    )
    log("R12 done")

    # summary: which conclusions hold under every check
    rows = []
    for cid in ("R1", "R2", "R3", "R4", "R5", "R8", "R11", "R12"):
        for name, c in results[cid]["conclusions"].items():
            rows.append({"check": cid, "conclusion": name, "holds": c["holds"]})
    keys = ("H1", "H2", "H3", "H4")
    table = {}
    for key in keys:
        cells = {r["check"]: r["holds"] for r in rows if r["conclusion"] == key}
        table[key] = {
            "primary": base_concl.get(key, {}).get("holds"),
            "by_check": cells,
            "holds_under_every_check_that_tests_it": all(cells.values()) if cells else None,
        }
    extra = [r for r in rows if r["conclusion"] not in keys]
    ratios: dict[str, list[float]] = {"levels": [], "changes": []}
    for cid in ("R2", "R3", "R5", "R11"):
        for rec in results[cid]["methods"].values():
            for kind in ("levels", "changes"):
                ratios[kind] += list(rec.get("coarse_block_width_ratio", {}).get(kind, {}).values())
    for lv in results["R4"]["levels"].values():
        for rec in lv["methods"].values():
            ratios["levels"] += list(rec["coarse_block_width_ratio"]["levels"].values())
    ev.write_json(
        "robustness/summary.json",
        {
            "note": "For each pre-registered conclusion, whether it holds on the primary run and under each must-have check that re-reads it (SCP-A for H1, H3 and H4; every built method for H2). H1: pooled bottom-decile coverage below 88% and a gap CI that excludes zero. H2: no method keeps every decile-year at 88% or more (the primary outcome). H3: adding flagged sales lowers bottom-decile coverage (CI below zero). H4: the repeat-sale above-interval contrast's CI lies above zero. A check that does not change what a conclusion needs is not listed for it. CIs from the 500-replicate robustness draws (R1: the primary 2,000).",
            **common,
            "conclusions": table,
            "other_readings": extra,
            "r11_moves_more_than_1_point": {
                m: v["moves_more_than_1_point"]
                for m, v in results["R11"]["registered_rule"]["by_method"].items()
            },
            "r3_full_gap_below_half_of_basic": results["R3"]["registered_rule"][
                "full_gap_below_half_of_basic"
            ],
            "coarse_block_sensitivity": {
                "note": "fix3. Robustness readouts report neighbourhood x month intervals (the "
                "coarse check is registered for H1-H4 only). Ratios of the neighbourhood x test "
                "year interval's width (500 replicates, 'robustness/nbhd_year') to the reported "
                "one, over every method: pooled levels (overall, cheapest and most expensive "
                "decile, gap) of R2, R3, R4, R5 and R11, and their changes vs the primary run "
                "(R2, R3, R5, R11). R1 equals H3, whose numbers carry the coarse rule in "
                "results/headline.json; R8 and R12 are not included.",
                "levels": ev.summarize_ratios(ratios["levels"]),
                "changes_vs_primary": ev.summarize_ratios(ratios["changes"]),
            },
        },
    )
    if tier == "all":
        run_optional(
            cfg,
            ev,
            iv,
            preds,
            intervals,
            context,
            E0,
            boot,
            boot_c,
            base,
            base_concl,
            common,
            save,
            variant,
            results,
        )
    ev.update_runtime("robust", {"seconds": round(time.time() - t0, 1)})
    log(f"robustness done in {time.time() - t0:.0f} s")


def run_optional(
    cfg,
    ev,
    iv,
    preds,
    intervals,
    context,
    E0,
    boot,
    boot_c,
    base,
    base_concl,
    common,
    save,
    variant,
    results,
) -> None:
    """The optional checks R6, R10 and R9 (R7 not run; docs/decisions.md 117) on the must-have
    run's draws, frame and primary statistics, so every change is paired with the primary run.
    Writes results/robustness/R6.json, R10.json, R9.json and summary_optional.json."""
    alpha = float(cfg["alpha"])
    k = int(cfg["groups"]["price_deciles"])
    min_n = int(cfg["groups"]["min_test_sales_for_worst_group"])
    threshold = float(cfg["groups"]["h2_threshold"])
    h1_thr = float(cfg["decision_rules"]["h1_bottom_decile_material_below"])
    margin = float(cfg["decision_rules"]["h4_equivalence_margin"])
    frozen = P.load_frozen()["conformal"]
    gamma, rho = frozen["aci_gamma"], frozen["tcp_rho"]
    years = [int(t) for t in cfg["protocol"]["test_years"]]
    periods = [str(t) for t in years] + ["pooled"]
    base_stats, base_stats_c = base["_stats"], base["_stats_c"]
    rid_all = np.concatenate([intervals[t]["row_id"].to_numpy() for t in sorted(intervals)])
    memo0 = memo_codes(E0, rid_all, context, cfg, lambda o: P.split_purpose("arm_a_calibration", o))
    if not np.array_equal(memo0, E0["memo"].to_numpy()):
        raise AssertionError("memo_codes does not reproduce the primary memorization groups")
    prim_q = json.loads((RESULTS_DIR / "intervals.json").read_text())["origins"]
    mem_primary = memorization_reading(ev, E0, boot, alpha, k, margin)

    # R6: three other calibration seeds for arm A
    seeds: dict[str, Any] = {}
    for kk in R6_SEEDS:
        frames, q6 = {}, {}
        for t in years:
            v6 = pd.read_parquet(ROBUST_PRED_DIR / f"r6_seed{kk}_origin_{t}.parquet")
            fr = arm_a_variant_frame(v6, preds[t], "in_cal_r6")
            f6, meta = iv.build(
                fr, t, cfg, ARM_A, alpha, gamma=gamma, rho=rho, columns=iv.variant_columns(a="r6_a")
            )
            frames[t] = f6
            q6[str(t)] = {
                "scp_a_q": meta["methods"]["scp_a"]["q"],
                "tcp_q": meta["methods"]["tcp"]["q"],
                "n_cal": meta["n_cal_a"],
                "primary_scp_a_q": prim_q[str(t)]["methods"]["scp_a"]["q"],
            }
        E6 = swap_bounds(E0, frames, ARM_A)
        E6["memo"] = memo_codes(E6, rid_all, context, cfg, lambda o, kk=kk: r6_purpose(o, kk))
        res6 = summarize_variant(
            ev,
            E6,
            ARM_A,
            boot,
            alpha,
            periods,
            years,
            k,
            min_n,
            base_stats,
            boot_c=boot_c,
            base_c=base_stats_c,
        )
        seeds[str(kk)] = {
            "split": f"r6_seed{kk}/arm_a_calibration/<test year>",
            "methods": res6["methods"],
            "quantiles": q6,
            "conclusions": conclusions(
                {"methods": {**base["methods"], **res6["methods"]}}, threshold, h1_thr
            ),
            "memorization_check": memorization_reading(ev, E6, boot, alpha, k, margin),
        }
        log(f"R6 seed {kk} done")
    concl6: dict[str, Any] = {}
    for key in ("H1", "H2", "H3", "H4"):
        per = {sd: rec["conclusions"][key]["holds"] for sd, rec in seeds.items()}
        concl6[key] = {"holds": all(per.values()), "by_seed": per}
    spread: dict[str, Any] = {}
    for m in ARM_A:
        spread[m] = {}
        for key in POOLED_KEYS:
            prim = base["methods"][m]["pooled"][key]["estimate"]
            vals = [seeds[sd]["methods"][m]["pooled"][key]["estimate"] for sd in seeds]
            spread[m][key] = {
                "primary": prim,
                "seeds": vals,
                "min": min([prim, *vals]),
                "max": max([prim, *vals]),
            }
    memo_spread: dict[str, Any] = {}
    for name, get in (
        ("above_difference_fitting_minus_calibration", lambda b: b),
        ("unseen_share_of_fitting_excess", lambda b: b["post_hoc"]),
    ):
        prim = get(mem_primary["bottom_decile"])[name]["estimate"]
        vals = [
            get(rec["memorization_check"]["bottom_decile"])[name]["estimate"]
            for rec in seeds.values()
        ]
        memo_spread[name] = {
            "primary": prim,
            "seeds": vals,
            "min": min([prim, *vals]),
            "max": max([prim, *vals]),
        }
    save(
        "R6",
        {
            "seeds": seeds,
            "conclusions": concl6,
            "primary_conclusions": base_concl,
            "primary_memorization_check": mem_primary,
            "spread_over_splits": spread,
            "memorization_spread_over_splits": memo_spread,
            "note": "Each seed redraws arm A's PIN-grouped 20% calibration split with the "
            "registered seed and its own purpose string, refits arm A's point model on the other "
            "80% (arm A's own early-stopping draw) and rebuilds SCP-A and TCP; arm B, the deciles "
            "and the test sales are unchanged. Conclusions hold for R6 when they hold under all "
            "three seeds (H2 re-read on the primary methods with the seed's SCP-A and TCP). The "
            "memorization check regroups repeat sales by each seed's split and is read on these "
            "500 neighbourhood x month draws, next to the primary split on the same draws "
            "(post-hoc: not registered for R6). spread_over_splits gives the pooled estimates of "
            "the primary split and the three seeds; memorization_spread_over_splits the same for "
            "the cheapest decile's fitting-minus-calibration difference and the post-hoc share "
            "of the fitting-portion excess that remains when the model never saw the earlier "
            "sale.",
        },
    )
    log("R6 done")

    # R10: all prior years as the training window
    first_day = pd.Timestamp(
        year=int(pd.DatetimeIndex(context["meta_sale_date"]).min().year), month=1, day=1
    )
    same_window = [
        t
        for t in years
        if r10_origin(P.make_origin(t, cfg), first_day).window_start
        == P.make_origin(t, cfg).window_start
    ]

    def r10_frame(t: int) -> pd.DataFrame:
        pr = preds[t]
        if t in same_window:
            return pr.assign(**{new: pr[old].to_numpy() for old, new in R10_RENAME.items()})
        fr = (
            pd.read_parquet(ROBUST_PRED_DIR / f"r10_origin_{t}.parquet")
            .rename(columns=R10_RENAME)
            .merge(pr[["row_id", "full_b"]], on="row_id", how="left")
        )
        for col in ("in_cal_b", "in_test"):
            if not np.array_equal(
                fr.loc[fr[col], "row_id"].to_numpy(), pr.loc[pr[col], "row_id"].to_numpy()
            ):
                raise AssertionError(f"R10's {col} rows differ from the primary run's")
        if fr.loc[fr["in_cal_b"] | fr["in_test"], "full_b"].isna().any():
            raise AssertionError(
                "the decile reference is missing on an arm B calibration or test row"
            )
        return fr

    r10_cols = iv.variant_columns(
        a="r10_a", b="r10_b", qlo="r10_q05", qhi="r10_q95", sigma="r10_sigma"
    )
    variant(
        "R10",
        r10_cols,
        frames_from=r10_frame,
        note="Every model refit on all prior years (window from January 2017; arm A's PIN-grouped "
        "split and arm B's dates otherwise as in the primary run; arm A's calibration set grows "
        "with the window). The deciles stay the primary reference. The "
        + " and ".join(map(str, same_window))
        + " window already starts in January 2017, so its intervals are the primary ones.",
    )
    results["R10"].update(
        {
            "same_window_as_primary": same_window,
            "n_cal_a_by_year": {str(t): int(r10_frame(t)["in_cal_a"].sum()) for t in years},
            "primary_n_cal_a_by_year": {str(t): prim_q[str(t)]["n_cal_a"] for t in years},
            "point_accuracy": point_accuracy(preds, r10_frame, {"a": "r10_a", "b": "r10_b"}, years),
        }
    )
    ev.write_json(
        "robustness/R10.json",
        {"check": "R10", "what": CHECK_TEXT["R10"], **common, **results["R10"]},
    )
    log("R10 done")

    # R9: the one-year-lagged price index as a feature
    def r9_frame(t: int) -> pd.DataFrame:
        extra = pd.read_parquet(ROBUST_PRED_DIR / f"r9_origin_{t}.parquet")
        if not np.array_equal(extra["row_id"].to_numpy(), preds[t]["row_id"].to_numpy()):
            raise AssertionError("R9 predictions do not line up with data/predictions")
        return preds[t].assign(**{c: extra[c].to_numpy() for c in extra.columns if c != "row_id"})

    variant(
        "R9",
        iv.variant_columns(a="r9_a", b="r9_b"),
        frames_from=r9_frame,
        note="Both arms' point models refit with the lagged index added; CQR-B and MCQR-dec keep "
        "the primary quantile models and NCP-B the primary sigma-hat.",
    )
    results["R9"].update(
        {
            "ihs_lag": json.loads((ROBUST_PRED_DIR / "r9_ihs_lag.json").read_text()),
            "index_revisions": index_revisions(),
            "new_tract_ids": new_tracts(),
            "point_accuracy": point_accuracy(preds, r9_frame, {"a": "r9_a", "b": "r9_b"}, years),
        }
    )
    ev.write_json(
        "robustness/R9.json",
        {"check": "R9", "what": CHECK_TEXT["R9"], **common, **results["R9"]},
    )
    log("R9 done")

    # summary of the optional checks (summary.json keeps the must-have checks only)
    optional = ("R6", "R10", "R9")
    table = {}
    for key in ("H1", "H2", "H3", "H4"):
        cells = {
            cid: results[cid]["conclusions"][key]["holds"]
            for cid in optional
            if key in results[cid]["conclusions"]
        }
        table[key] = {
            "primary": base_concl.get(key, {}).get("holds"),
            "by_check": cells,
            "holds_under_every_check_that_tests_it": all(cells.values()) if cells else None,
        }
    other = [
        {
            "check": "R6",
            "conclusion": f"H4 memorization check, calibration seed {sd}",
            "decision": rec["memorization_check"]["decision"],
            "holds": rec["memorization_check"]["decision"] == mem_primary["decision"],
        }
        for sd, rec in seeds.items()
    ]
    ratios: dict[str, list[float]] = {"levels": [], "changes": []}
    recs = [m for sd in seeds.values() for m in sd["methods"].values()]
    recs += [m for cid in ("R10", "R9") for m in results[cid]["methods"].values()]
    for rec in recs:
        for kind in ("levels", "changes"):
            ratios[kind] += list(rec.get("coarse_block_width_ratio", {}).get(kind, {}).values())
    ev.write_json(
        "robustness/summary_optional.json",
        {
            "note": "The optional checks run on Day 6, in the order R6, R10, R9 (registered order: "
            "R6, R7, R9, R10; R7 was not run; docs/decisions.md 117). For each pre-registered "
            "conclusion, whether it holds on the primary run and under each optional check that "
            "re-reads it, read as in summary.json; R6 holds when it holds under all three "
            "calibration seeds. other_readings: H4's memorization check under each seed, which "
            "'holds' when its decision equals the primary split's on the same 500 draws "
            "(primary_memorization_decision).",
            **common,
            "order_run": list(optional),
            "conclusions": table,
            "other_readings": other,
            "primary_memorization_decision": mem_primary["decision"],
            "not_run": NOT_RUN,
            "coarse_block_sensitivity": {
                "note": "Ratios of the neighbourhood x test year interval's width (500 replicates) "
                "to the reported neighbourhood x month one, over every method and seed: pooled "
                "levels and changes vs the primary run of R6, R10 and R9.",
                "levels": ev.summarize_ratios(ratios["levels"]),
                "changes_vs_primary": ev.summarize_ratios(ratios["changes"]),
            },
        },
    )


# ----------------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--fit", action="store_true", help="fit the R5 and R11 models")
    ap.add_argument("--tier", default="must", choices=("must", "all"))
    ap.add_argument("--years", type=int, nargs="*", help="test years to fit (default: all)")
    args = ap.parse_args()
    cfg = load_config()
    years = args.years or [int(t) for t in cfg["protocol"]["test_years"]]
    if args.fit:
        run_fit(cfg, years, args.tier)
        return 0
    run_robust(cfg, args.tier)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
