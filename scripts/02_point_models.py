"""Point models on the rolling origins (PREREGISTRATION.md 2.1-2.4).

    uv run python scripts/02_point_models.py --tune      # `make tune`: the 2020 origin only
    uv run python scripts/02_point_models.py             # `make point`: fits for 2021-2025
    uv run python scripts/02_point_models.py --metrics   # point metrics and ratio study by year

--tune runs the pre-registered LightGBM grid on the 2020 tuning origin: arm B fits January 2017 to
June 2019 (early stopping on April-June 2019); each configuration is scored by the RMSE of log
price on validated July-December 2019 sales, using forward predictions (time frozen at 30 June
2019) plus the trend correction. The winner is written to configs/frozen.yaml and the grid to
results/tuning.json. It then fits the 2020 origin's arm A and arm B models, whose predictions the
ACI gamma and TCP rho choice uses (2020 is never reported). Like every run, --tune loads the whole
filtered file, and the category dictionary spans all years (docs/decisions.md 41: codes, never
prices); but no 2020-2025 sale enters a fit, early stopping, a trend index or the grid's score. The
2020 sales only get predictions, which `03_intervals.py --tune` scores.

The default run fits, for each test year 2021-2025 and with the frozen settings: arm A and arm B
point models; arm B's 5% and 95% quantile models (CQR); sigma-hat (a LightGBM L2 regression of
out-of-fold absolute residuals from 3 PIN-grouped folds inside arm B's fitting portion, floored at
its 1st percentile there); and the basic 25-feature model on both arms (R3). Every model is saved as
LightGBM text under data/models/origin_<t>/ with a JSON sidecar, after its inputs are checked
against the whitelist; a fit whose parameters, input columns, input content (feature matrix,
category dictionary, target and dates) and rows match a saved model is loaded instead, so an
interrupted run resumes and a changed input is always refit. Predictions for the calibration and
test rows go to data/predictions/origin_<t>.parquet (git-ignored).

--metrics writes results/point_metrics.json: RMSE, MAE, R-squared and MdAPE, and the IAAO ratio
study (COD, PRD, PRB, VEI) by test year, pooled, and by predicted-price decile, on validated and on
all test sales, with the trend correction on and off; each model's trend slopes and rounds; each
point model's accuracy on its own arm's calibration sales; and each point model's split-gain
shares (categorical inputs together, and its top five inputs).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from avmcp.config import RESULTS_DIR, cap_threads, load_config

cap_threads()

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from avmcp import data as D
from avmcp import features as F
from avmcp import groups as G
from avmcp import point as P
from avmcp import ratio_study as R

GRID_BUDGET_SECONDS = 2 * 3600  # pre-registered: past two hours, fix the learning rate at 0.05
ARMS = ("a", "b")
# name -> (feature set, arm, objective, quantile level)
MODEL_SPECS: dict[str, tuple[str, str, str, float | None]] = {
    "full_a": ("full", "a", "regression", None),
    "full_b": ("full", "b", "regression", None),
    "q05_b": ("full", "b", "quantile", 0.05),
    "q95_b": ("full", "b", "quantile", 0.95),
    "basic_a": ("basic", "a", "regression", None),
    "basic_b": ("basic", "b", "regression", None),
}
TUNING_MODELS = ("full_a", "full_b")
POINT_MODELS = ("full_a", "full_b", "basic_a", "basic_b")
# each point model's own calibration rows: arm A's held-out homes inside the window, arm B's
# July-December of t-1 (forecast up to six months ahead)
CALIBRATION_ROWS = {
    "full_a": "in_cal_a",
    "basic_a": "in_cal_a",
    "full_b": "in_cal_b",
    "basic_b": "in_cal_b",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------- data


class Data:
    """The filtered 2026 sample with its feature matrix (one dictionary of category levels)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        cols = P.model_columns("full")
        self.df = D.load_sales(2026, columns=cols + P.BASE_COLUMNS)
        self.df["row_id"] = np.arange(len(self.df), dtype=np.int32)
        cats = F.categorical_features(F.load_upstream_schema(2026))
        self.levels = P.category_levels(self.df, cats)
        self.X = P.feature_frame(self.df, cols, self.levels)
        self.y = P.log_price(self.df)
        self.offset = P.time_day_offset(self.df)
        self.dates = pd.DatetimeIndex(self.df[P.DATE])
        self.inputs = P.inputs_digest(self.X, self.y, self.dates, self.levels)

    def columns(self, kind: str) -> list[str]:
        return P.model_columns(kind)

    def end_value(self, date: pd.Timestamp) -> float:
        return P.day_value(date, self.offset)


def arm_masks(data: Data, o: P.Origin, arm: str) -> dict[str, np.ndarray]:
    return P.arm_a_masks(data.df, o, data.cfg) if arm == "a" else P.arm_b_masks(data.df, o)


def arm_end(o: P.Origin, arm: str) -> pd.Timestamp:
    """Last day of the arm's fitting window: forward predictions freeze time here."""
    return o.window_end if arm == "a" else o.b_fit_end


def es_view_for(data: Data, o: P.Origin, arm: str):
    """Arm B's early-stopping months lie after its early-stopping fit, so their time is frozen at
    that fit's last day; arm A's early-stopping PINs are inside the window and keep their dates."""
    if arm == "a":
        return None
    end_value = data.end_value(o.b_es_fit_end)
    return lambda Z: P.forward_view(Z, end_value)


def date_range(dates: pd.DatetimeIndex, mask: np.ndarray) -> list[str]:
    d = dates[mask]
    return [str(d.min().date()), str(d.max().date())] if len(d) else []


# ------------------------------------------------------------------------------- fits


def fit_point_like(
    data: Data,
    o: P.Origin,
    name: str,
    settings: dict[str, Any],
    masks: dict[str, dict[str, np.ndarray]],
    target: np.ndarray | None = None,
    trend: bool = True,
    model_dir: Path = P.MODEL_DIR,
) -> tuple[lgb.Booster, dict[str, Any]]:
    """Fit (or load) one model with early stopping and refit; add its trend index if asked.
    `model_dir` is data/models except for a robustness check that refits on other rows (R10)."""
    cfg = data.cfg
    kind, arm, objective, alpha = MODEL_SPECS.get(name, ("full", "b", "regression", None))
    cols = data.columns(kind)
    m = masks[arm]
    y = data.y if target is None else target
    params = P.lgb_params(settings, objective, cfg, alpha=alpha)
    pm = cfg["point_model"]
    end = arm_end(o, arm)
    key = P.fit_key(
        params,
        cols,
        m["fit"],
        m["es"],
        inputs=data.inputs,
        max_rounds=pm["max_rounds"],
        patience=pm["early_stopping_rounds"],
        es_freeze=str(o.b_es_fit_end.date()) if arm == "b" else None,
        target="log_price" if target is None else P.array_digest(target[m["fit"]]),
        trend=trend,
    )
    path = model_dir / f"origin_{o.test_year}" / f"{name}.txt"
    cached = P.load_cached(path, key)
    if cached is not None:
        log(f"  {name}: loaded ({cached[1]['best_iteration']} rounds)")
        return cached
    X = data.X[cols]
    booster, info = P.fit_early_stopping_refit(
        X,
        y,
        m["fit"],
        m["es"],
        params,
        pm["max_rounds"],
        pm["early_stopping_rounds"],
        es_view=es_view_for(data, o, arm),
    )
    side: dict[str, Any] = {
        "key": key,
        "model": name,
        "origin": o.test_year,
        "arm": arm,
        "features": kind,
        "objective": objective,
        "alpha": alpha,
        "params": params,
        "lightgbm": lgb.__version__,
        "window_end": str(end.date()),
        "fit_dates": date_range(data.dates, m["fit"]),
        "early_stopping_dates": date_range(data.dates, m["es"]),
        **info,
    }
    if trend:
        fit = m["fit"]
        side["trend"] = P.trend_index(
            lambda Z: P.predict(booster, Z, cfg["threads"]),
            X.loc[fit],
            data.dates[fit],
            data.y[fit],
            end,
            data.end_value(end),
            int(pm["trend"]["window_months"]),
        )
    P.check_and_save(booster, path, side)
    log(
        f"  {name}: {info['best_iteration']} rounds, {info['seconds_early_stopping'] + info['seconds_refit']:.0f} s"
    )
    return booster, side


def fit_sigma(
    data: Data,
    o: P.Origin,
    settings: dict[str, Any],
    masks: dict[str, dict[str, np.ndarray]],
    rounds: int,
    model_dir: Path = P.MODEL_DIR,
) -> tuple[lgb.Booster, dict[str, Any]]:
    """sigma-hat: out-of-fold absolute residuals from 3 PIN-grouped folds inside arm B's fitting
    portion (fold models use arm B's number of rounds), then an L2 regression of them."""
    cfg = data.cfg
    cols = data.columns("full")
    X = data.X[cols]
    fitb = masks["b"]["fit"]
    folds = P.sigma_folds(data.df, o, cfg)
    params = P.lgb_params(settings, "regression", cfg)
    oof = np.full(len(data.y), np.nan)
    fold_rounds = int(rounds)
    for k in range(int(cfg["sigma_model"]["folds"])):
        train = fitb & (folds != k)
        held = fitb & (folds == k)
        path = model_dir / f"origin_{o.test_year}" / f"sigma_fold{k}_b.txt"
        key = P.fit_key(params, cols, train, inputs=data.inputs, rounds=fold_rounds)
        cached = P.load_cached(path, key)
        if cached is None:
            t0 = time.time()
            booster = P.fit_fixed_rounds(X, data.y, train, params, fold_rounds)
            P.check_and_save(
                booster,
                path,
                {
                    "key": key,
                    "model": f"sigma_fold{k}_b",
                    "origin": o.test_year,
                    "params": params,
                    "rounds": fold_rounds,
                    "rows_fit": int(train.sum()),
                    "rows_out_of_fold": int(held.sum()),
                    "seconds": round(time.time() - t0, 1),
                },
            )
            log(f"  sigma fold {k}: {fold_rounds} rounds")
        else:
            booster = cached[0]
        # out-of-fold rows lie inside the window: their own sale day, no trend correction
        oof[held] = P.predict(booster, X.loc[held], cfg["threads"])
    target = np.abs(data.y - oof)
    if np.isnan(target[fitb]).any():
        raise RuntimeError("missing out-of-fold residuals")
    booster, side = fit_point_like(
        data, o, "sigma_b", settings, masks, target=target, trend=False, model_dir=model_dir
    )
    if "floor" not in side:
        fitted = P.predict(booster, X.loc[fitb], cfg["threads"])
        side["floor"] = float(np.percentile(fitted, 1))
        side["fold_rounds"] = fold_rounds
        side["oof_abs_residual_median"] = float(np.median(target[fitb]))
        path = model_dir / f"origin_{o.test_year}" / "sigma_b.json"
        path.write_text(json.dumps(side, indent=1, default=str) + "\n")
    if not side["floor"] > 0:
        raise RuntimeError(f"sigma-hat floor is not positive: {side['floor']}")
    return booster, side


def write_predictions(
    data: Data,
    o: P.Origin,
    masks: dict[str, dict[str, np.ndarray]],
    models: dict[str, tuple[lgb.Booster, dict[str, Any]]],
    path: Path | None = None,
) -> dict[str, Any]:
    """Predictions on arm A's and arm B's calibration rows and on every test-year row, to
    data/predictions/origin_<t>.parquet unless `path` names another file (R10)."""
    cfg = data.cfg
    test = P.test_mask(data.df, o)
    rows = masks["a"]["cal"] | masks["b"]["cal"] | test
    out = pd.DataFrame(
        {
            "row_id": data.df["row_id"].to_numpy()[rows],
            "sale_date": data.dates[rows],
            "sale_year": data.df["sale_year"].to_numpy()[rows],
            "validated": P.validated(data.df)[rows],
            "price": data.df[P.TARGET].to_numpy(dtype=float)[rows],
            "y": data.y[rows],
            "in_cal_a": masks["a"]["cal"][rows],
            "in_cal_b": masks["b"]["cal"][rows],
            "in_test": test[rows],
        }
    )
    slopes: dict[str, float] = {}
    for name, (booster, side) in models.items():
        kind, arm, _objective, _alpha = MODEL_SPECS.get(name, ("full", "b", "regression", None))
        X = data.X.loc[rows, data.columns(kind)]
        end = arm_end(o, arm)
        raw = P.predict(booster, P.forward_view(X, data.end_value(end)), cfg["threads"])
        if name == "sigma_b":
            out["sigma_b"] = np.maximum(raw, side["floor"])
            continue
        # quantile models shift with arm B's point-model trend (the market level), not their own
        slope = side["trend"]["slope"] if "trend" in side else models["full_b"][1]["trend"]["slope"]
        slopes[name] = slope
        out[f"{name}_raw"] = raw
        out[name] = raw + P.trend_correction(out["sale_date"], end, slope)
    for arm in ARMS:
        out[f"months_after_{arm}"] = P.months_after(out["sale_date"], arm_end(o, arm))
    path = P.PRED_DIR / f"origin_{o.test_year}.parquet" if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    meta = {
        "origin": o.as_dict(),
        "rows": int(len(out)),
        "slopes": slopes,
        "models": sorted(models),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    log(f"  predictions: {len(out):,} rows -> {path.relative_to(P.PRED_DIR.parent.parent)}")
    return meta


def run_origin(data: Data, t: int, settings: dict[str, Any], names: tuple[str, ...]) -> None:
    o = P.make_origin(t, data.cfg)
    masks = {arm: arm_masks(data, o, arm) for arm in ARMS}
    test = P.test_mask(data.df, o)
    check_origin(data, o, masks, test)
    log(
        f"origin {t}: "
        + ", ".join(f"{a}.{k}={int(v.sum()):,}" for a in ARMS for k, v in masks[a].items())
    )
    models: dict[str, tuple[lgb.Booster, dict[str, Any]]] = {}
    for name in names:
        if name == "sigma_b":
            continue
        models[name] = fit_point_like(
            data, o, name, settings, masks, trend=MODEL_SPECS[name][2] == "regression"
        )
    if "sigma_b" in names:
        models["sigma_b"] = fit_sigma(
            data, o, settings, masks, models["full_b"][1]["best_iteration"]
        )
    write_predictions(data, o, masks, models)


def check_origin(data: Data, o: P.Origin, masks: dict, test: np.ndarray) -> None:
    """The split guards of PREREGISTRATION.md section 2.5 (disjoint PIN sets in arm A, ordered
    dates in arm B) on the real rows (also covered by tests/test_splits.py)."""
    d = data.dates
    pins = data.df["pin_bucket"].to_numpy()
    a, b = masks["a"], masks["b"]
    if np.intersect1d(pins[a["fit"]], pins[a["cal"]]).size:
        raise AssertionError(
            "arm A: a PIN bucket is in both the fitting and the calibration portion"
        )
    if not (d[b["fit"]].max() < d[b["cal"]].min() <= d[b["cal"]].max() < d[test].min()):
        raise AssertionError("arm B: fitting, calibration and test dates are not ordered")
    if d[a["fit"] | a["cal"]].max() >= d[test].min():
        raise AssertionError("arm A: window overlaps the test year")


# ------------------------------------------------------------------------------- tune


def run_tune(data: Data) -> None:
    cfg = data.cfg
    t = int(cfg["protocol"]["tuning_origin"])
    o = P.make_origin(t, cfg)
    mb = P.arm_b_masks(data.df, o)
    used = mb["fit"] | mb["cal"]
    if data.dates[used].max() >= pd.Timestamp(year=t, month=1, day=1):
        raise AssertionError("tuning rows must end before the tuning origin's year")
    end, end_value = o.b_fit_end, data.end_value(o.b_fit_end)
    cal = mb["cal"]
    X = data.X[data.columns("full")]
    P.TUNING_DIR.mkdir(parents=True, exist_ok=True)
    fallback_lr = float(cfg["point_model"]["grid_fallback_learning_rate"])
    results, seconds, fallback = [], {}, False
    pm = cfg["point_model"]
    for c in P.grid_configs(cfg):
        name = P.config_name(c)
        params = P.lgb_params(c, "regression", cfg)
        key = P.fit_key(
            params, data.columns("full"), mb["fit"], mb["es"], cal, inputs=data.inputs, stage="tune"
        )
        cache = P.TUNING_DIR / f"{name}.json"
        if cache.exists() and json.loads(cache.read_text()).get("key") == key:
            rec = json.loads(cache.read_text())
        else:
            if c["learning_rate"] != fallback_lr and sum(seconds.values()) > GRID_BUDGET_SECONDS:
                fallback = True
                log("grid past two hours: learning rate fixed at the fallback value")
                break
            t0 = time.time()
            booster, info = P.fit_early_stopping_refit(
                X,
                data.y,
                mb["fit"],
                mb["es"],
                params,
                pm["max_rounds"],
                pm["early_stopping_rounds"],
                es_view=es_view_for(data, o, "b"),
            )
            fit = mb["fit"]
            tr = P.trend_index(
                lambda Z, b=booster: P.predict(b, Z, cfg["threads"]),
                X.loc[fit],
                data.dates[fit],
                data.y[fit],
                end,
                end_value,
                int(pm["trend"]["window_months"]),
            )
            raw = P.predict(booster, P.forward_view(X.loc[cal], end_value), cfg["threads"])
            pred = raw + P.trend_correction(data.dates[cal], end, tr["slope"])
            resid = data.y[cal] - pred
            rec = {
                "key": key,
                "config": c,
                "best_iteration": info["best_iteration"],
                "hit_max_rounds": info["hit_max_rounds"],
                "early_stopping_l2": info["es_score"],
                "rmse_log": float(np.sqrt(np.mean(resid**2))),
                "rmse_log_no_trend": float(np.sqrt(np.mean((data.y[cal] - raw) ** 2))),
                "mae_log": float(np.mean(np.abs(resid))),
                "trend_slope": tr["slope"],
                "seconds": round(time.time() - t0, 1),
            }
            cache.write_text(json.dumps(rec, indent=1) + "\n")
            log(
                f"{name}: rmse {rec['rmse_log']:.5f}, {rec['best_iteration']} rounds, {rec['seconds']:.0f} s"
            )
        results.append(rec)
        seconds[name] = rec["seconds"]
    eligible = [r for r in results if not fallback or r["config"]["learning_rate"] == fallback_lr]
    best = min(eligible, key=lambda r: (r["rmse_log"], json.dumps(r["config"], sort_keys=True)))
    grid = sorted(
        ({k: v for k, v in r.items() if k not in ("key", "seconds")} for r in results),
        key=lambda r: r["rmse_log"],
    )
    summary = {
        "note": (
            "LightGBM grid on the 2020 tuning origin (never reported as a result). Arm B fits "
            "January 2017 to June 2019 with early stopping on April-June 2019, then refits on the "
            "whole fitting portion; each configuration is scored on validated July-December 2019 "
            "sales with forward predictions (time frozen at the fitting window's end) plus the "
            "trend correction. No 2020-2025 sale is used."
        ),
        "written_by": "scripts/02_point_models.py --tune",
        "origin": o.as_dict(),
        "rows": {
            "fit": int(mb["fit"].sum()),
            "early_stopping": int(mb["es"].sum()),
            "scored": int(cal.sum()),
        },
        "row_dates": {
            "fit": date_range(data.dates, mb["fit"]),
            "early_stopping": date_range(data.dates, mb["es"]),
            "scored": date_range(data.dates, cal),
        },
        "selection_rule": "lowest rmse_log (validated July-December 2019 sales, forward predictions plus the trend correction)",
        "configs_in_grid": len(P.grid_configs(cfg)),
        "configs_run": len(results),
        "fallback_learning_rate_fixed": fallback,
        "selected": best["config"],
        "selected_rmse_log": best["rmse_log"],
        "grid": grid,
    }
    (RESULTS_DIR / "tuning.json").write_text(json.dumps(summary, indent=1) + "\n")
    write_frozen(best["config"], fallback)
    update_runtime(
        "tune_grid", {"configs": len(results), "seconds_total": round(sum(seconds.values()), 1)}
    )
    log(
        f"selected {P.config_name(best['config'])} (rmse {best['rmse_log']:.5f}); configs/frozen.yaml written"
    )
    t0 = time.time()
    run_origin(data, t, best["config"], TUNING_MODELS)
    update_runtime("tune_origin_2020_models", {"seconds": round(time.time() - t0, 1)})


def write_frozen(settings: dict[str, Any], fallback: bool) -> None:
    """Freeze the selected LightGBM settings; keep any conformal settings already chosen."""
    old = P.load_frozen() if P.FROZEN_PATH.exists() else {}
    frozen = {
        "point_model": {k: settings[k] for k in sorted(settings)},
        "grid_fallback_learning_rate_fixed": bool(fallback),
        "conformal": old.get("conformal", {"aci_gamma": None, "tcp_rho": None}),
    }
    header = (
        "# Frozen settings, written by `make tune` (scripts/02_point_models.py --tune) from the 2020\n"
        "# tuning origin only (results/tuning.json). Every origin, arm and model type uses these\n"
        "# LightGBM settings (quantile and sigma-hat models with their own objective); early stopping\n"
        "# still picks the number of rounds per fit. The conformal block (ACI gamma, TCP rho) is\n"
        "# chosen on the same origin before any test-year interval exists. Do not edit by hand.\n"
    )
    P.FROZEN_PATH.write_text(header + yaml.safe_dump(frozen, sort_keys=False))


def update_runtime(stage: str, value: dict[str, Any]) -> None:
    """Wall-clock seconds on this machine; volatile, unlike every other results file."""
    path = RESULTS_DIR / "runtime.json"
    cur = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "note": "Machine-dependent wall-clock times (Apple M3 Pro, 5 threads, shared laptop); "
            "they differ between runs, unlike the other results files."
        }
    )
    cur[stage] = value
    path.write_text(json.dumps(cur, indent=1) + "\n")


# ----------------------------------------------------------------------------- metrics


def point_metrics(y: np.ndarray, yhat: np.ndarray, price: np.ndarray) -> dict[str, Any]:
    resid = y - yhat
    pred_dollars = np.exp(yhat)
    sst = float(np.sum((y - y.mean()) ** 2))
    out = {
        "n": int(len(y)),
        "rmse_log": float(np.sqrt(np.mean(resid**2))),
        "mae_log": float(np.mean(np.abs(resid))),
        "r2_log": float(1 - np.sum(resid**2) / sst) if sst > 0 else float("nan"),
        "mdape_pct": float(100 * np.median(np.abs(pred_dollars - price) / price)),
        "median_log_residual": float(np.median(resid)),
        "mean_log_residual": float(np.mean(resid)),
    }
    out.update(R.ratio_study(pred_dollars, price))
    return out


def calibration_metrics(pr: pd.DataFrame) -> dict[str, Any]:
    """Point metrics of each point model on its own arm's calibration rows (all validated)."""
    out = {}
    for name, col in CALIBRATION_ROWS.items():
        s = pr[pr[col]]
        out[name] = point_metrics(s["y"].to_numpy(), s[name].to_numpy(), s["price"].to_numpy())
    return out


def gain_shares(t: int, names: tuple[str, ...], top: int = 5) -> dict[str, Any]:
    """Share of each saved model's total split gain by input: the categorical inputs together and
    the `top` inputs with the most gain."""
    cats = set(F.categorical_features(F.load_upstream_schema(2026)))
    out: dict[str, Any] = {}
    for name in names:
        path = P.MODEL_DIR / f"origin_{t}" / f"{name}.txt"
        booster = lgb.Booster(model_file=str(path))
        gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype=float)
        share = dict(zip(booster.feature_name(), gain / gain.sum(), strict=True))
        order = sorted(share, key=lambda c: (-share[c], c))
        out[name] = {
            "inputs": len(share),
            "categorical_share": float(sum(v for c, v in share.items() if c in cats)),
            "top": [[c, float(share[c])] for c in order[:top]],
        }
    return out


def rounded(obj: Any, digits: int = 6) -> Any:
    if isinstance(obj, float):
        return round(obj, digits) if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v, digits) for v in obj]
    return obj


def run_metrics(cfg: dict[str, Any]) -> None:
    years = [int(t) for t in cfg["protocol"]["test_years"]]
    k = int(cfg["groups"]["price_deciles"])
    variants = [(m, True) for m in POINT_MODELS] + [(m, False) for m in POINT_MODELS]
    by_year: dict[str, Any] = {}
    by_decile: dict[str, Any] = {}
    pooled_parts: dict[str, list[pd.DataFrame]] = {}
    trend: dict[str, Any] = {}
    fits: dict[str, Any] = {}
    calibration: dict[str, Any] = {}
    calibration_parts: list[pd.DataFrame] = []
    gains: dict[str, Any] = {}
    for t in years:
        pr = pd.read_parquet(P.PRED_DIR / f"origin_{t}.parquet")
        cuts = G.decile_cuts(pr.loc[pr["in_cal_b"], "full_b"].to_numpy(), k)
        test = pr[pr["in_test"]].copy()
        test["decile"] = G.assign(test["full_b"].to_numpy(), cuts) + 1
        by_year[str(t)] = {}
        by_decile[str(t)] = {}
        for name, with_trend in variants:
            col = name if with_trend else f"{name}_raw"
            label = name if with_trend else f"{name}_no_trend"
            by_year[str(t)][label] = {}
            for sample in ("validated", "all"):
                s = test if sample == "all" else test[test["validated"]]
                by_year[str(t)][label][sample] = point_metrics(
                    s["y"].to_numpy(), s[col].to_numpy(), s["price"].to_numpy()
                )
                if with_trend and name in ("full_a", "full_b"):
                    by_decile[str(t)].setdefault(label, {})[sample] = [
                        {
                            "decile": int(dd),
                            **point_metrics(
                                g["y"].to_numpy(), g[col].to_numpy(), g["price"].to_numpy()
                            ),
                        }
                        for dd, g in s.groupby("decile", sort=True)
                    ]
        pooled_parts.setdefault("test", []).append(test)
        calibration[str(t)] = calibration_metrics(pr)
        calibration_parts.append(pr[pr["in_cal_a"] | pr["in_cal_b"]])
        gains[str(t)] = gain_shares(t, POINT_MODELS)
        trend[str(t)], fits[str(t)] = {}, {}
        for side_path in sorted((P.MODEL_DIR / f"origin_{t}").glob("*.json")):
            side = json.loads(side_path.read_text())
            name = side["model"]
            fits[str(t)][name] = {
                kk: side[kk]
                for kk in (
                    "best_iteration",
                    "rounds",
                    "rows_fit",
                    "rows_early_stopping",
                    "hit_max_rounds",
                    "floor",
                    "fit_dates",
                    "early_stopping_dates",
                )
                if kk in side
            }
            if "trend" in side:
                tr = side["trend"]
                trend[str(t)][name] = {
                    "window_end": side["window_end"],
                    "slope_quality_adjusted": tr["slope"],
                    "slope_raw_median_log_price": tr["slope_raw_median_price"],
                    "months": tr["months"],
                    "rows": tr["rows"],
                    "monthly_median_effect": tr["monthly_median_effect"],
                    "monthly_median_log_price": tr["monthly_median_log_price"],
                }
    allt = pd.concat(pooled_parts["test"], ignore_index=True)
    pooled: dict[str, Any] = {}
    for name, with_trend in variants:
        col = name if with_trend else f"{name}_raw"
        label = name if with_trend else f"{name}_no_trend"
        pooled[label] = {}
        for sample in ("validated", "all"):
            s = allt if sample == "all" else allt[allt["validated"]]
            pooled[label][sample] = point_metrics(
                s["y"].to_numpy(), s[col].to_numpy(), s["price"].to_numpy()
            )
    pooled_by_decile: dict[str, Any] = {}
    for name in ("full_a", "full_b"):
        pooled_by_decile[name] = {}
        for sample in ("validated", "all"):
            s = allt if sample == "all" else allt[allt["validated"]]
            pooled_by_decile[name][sample] = [
                {
                    "decile": int(dd),
                    **point_metrics(g["y"].to_numpy(), g[name].to_numpy(), g["price"].to_numpy()),
                }
                for dd, g in s.groupby("decile", sort=True)
            ]
    frozen = P.load_frozen()
    out = {
        "note": (
            "Next-year point forecasts for test years 2021-2025 (time frozen at the end of each "
            "model's fitting window, plus the trend correction unless marked no_trend). ratio = "
            "predicted value / sale price. 'validated' = algorithmic flag 0 (primary); 'all' adds "
            "flagged sales. Deciles are the reference predicted-price deciles (arm B's "
            "trend-corrected prediction, cut points from arm B's calibration predictions). Pooled = "
            "all five test years together. The 2020 tuning origin is not reported."
        ),
        "written_by": "scripts/02_point_models.py --metrics",
        "iaao": R.iaao_ranges(),
        "frozen_point_model": frozen["point_model"],
        "models": {
            "full_a": "arm A: 113 features, fit on a PIN-grouped random 80% of the 4-year window",
            "full_b": "arm B: 113 features, fit through 30 June of t-1",
            "basic_a": "arm A, basic 25-feature model (R3)",
            "basic_b": "arm B, basic 25-feature model (R3)",
        },
        "feature_counts": {
            "full": len(P.model_columns("full")),
            "basic": len(P.model_columns("basic")),
        },
        "by_year": by_year,
        "pooled_2021_2025": pooled,
        "by_decile": by_decile,
        "pooled_by_decile": pooled_by_decile,
        "trend": trend,
        "fits": fits,
        "calibration_rows": {
            "note": (
                "Accuracy of each point model on its own arm's calibration sales (validated): arm "
                "A's are PIN-held-out homes inside the fitting window, predicted at their own sale "
                "day with no trend correction (no forecast); arm B's are July-December of t-1, "
                "forecast up to six months past its fitting window with the trend correction. "
                "Pooled = the five origins' calibration rows together (a sale can count in "
                "several origins)."
            ),
            "by_origin": calibration,
            "pooled": calibration_metrics(pd.concat(calibration_parts, ignore_index=True)),
        },
        "gain_importance": {
            "note": (
                "Share of each saved point model's total split gain (LightGBM gain importance) "
                "carried by its categorical inputs together, and its five inputs with the most "
                "gain. Gain measures what the trees split on, not causal importance."
            ),
            **gains,
        },
    }
    (RESULTS_DIR / "point_metrics.json").write_text(json.dumps(rounded(out), indent=1) + "\n")
    log("wrote results/point_metrics.json")


# -------------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--tune", action="store_true", help="2020 tuning origin: grid, frozen settings, 2020 models"
    )
    ap.add_argument("--metrics", action="store_true", help="point metrics from saved predictions")
    ap.add_argument("--years", type=int, nargs="*", help="test years to fit (default: all)")
    args = ap.parse_args()
    cfg = load_config()
    if args.metrics:
        run_metrics(cfg)
        return 0
    t0 = time.time()
    data = Data(cfg)
    log(f"loaded {len(data.df):,} rows x {data.X.shape[1]} features in {time.time() - t0:.0f} s")
    if args.tune:
        run_tune(data)
        return 0
    settings = P.load_frozen()["point_model"]
    years = args.years or [int(t) for t in cfg["protocol"]["test_years"]]
    if set(years) & {int(cfg["protocol"]["tuning_origin"])}:
        sys.exit("the tuning origin is fitted by --tune")
    names = ("full_a", "full_b", "q05_b", "q95_b", "basic_a", "basic_b", "sigma_b")
    for t in years:
        t1 = time.time()
        run_origin(data, t, settings, names)
        update_runtime(f"point_origin_{t}", {"seconds": round(time.time() - t1, 1)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
