"""Rolling-origin windows, the feature matrix, LightGBM fits, time freezing and the trend correction.

Spec sections 5.1, 5.2 and 6.2; PREREGISTRATION.md sections 2.1-2.4. Rules enforced here:

- **Windows.** For test year t: training window 1 Jan t-4 to 31 Dec t-1 (validated sales only).
  Arm A splits it by PIN bucket (20% calibration, then a PIN-grouped 10% of the fitting portion for
  early stopping). Arm B fits 1 Jan t-4 to 30 Jun t-1 (early stopping on the last 3 months) and
  calibrates on 1 Jul to 31 Dec t-1. The test set is every filtered sale of year t.
- **Forward predictions** set `time_sale_day` to the last day of the model's fitting window
  (`forward_view`); a row inside the window keeps its own sale day. The other calendar features
  keep their actual values, which are known when a value is requested.
- **Trend correction** is `slope x max(0, months after the fitting window's end)`
  (`trend_correction`), so it is zero for every in-window row (arm A's calibration set). The slope
  is a Theil-Sen fit to the monthly median of the model's own time effect,
  `yhat(x, actual sale day) - yhat(x, window-end day)`, over fitting-portion rows of the last 24
  months (`trend_index`, which refuses rows after the window end).
- **Early stopping, then refit.** Early stopping picks the number of rounds; the model is refit on
  the whole fitting portion with that number (docs/decisions.md 17).
- Random splits use the salt-free `pin_bucket` through `avmcp.splits`, never the salted IDs.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from avmcp import features as F
from avmcp import splits as S
from avmcp.config import CONFIG_DIR, DATA_DIR

MODEL_DIR = DATA_DIR / "models"
PRED_DIR = DATA_DIR / "predictions"
TUNING_DIR = DATA_DIR / "tuning"
FROZEN_PATH = CONFIG_DIR / "frozen.yaml"
DAYS_PER_MONTH = 365.25 / 12
EPOCH = pd.Timestamp("1970-01-01")
TIME_COL = "time_sale_day"
TARGET = "meta_sale_price"
DATE = "meta_sale_date"
# Version of the feature-matrix construction (category_levels, feature_frame, log_price). Bump it
# whenever their meaning changes: it enters every fit key, so cached models are then refit.
FEATURE_FRAME_VERSION = 1

# columns every modelling step reads from the filtered sample, besides the features
BASE_COLUMNS = ["meta_sale_price", "meta_sale_date", "sale_year", "sv_algo_outlier", "pin_bucket"]


# ------------------------------------------------------------------------------ origins


@dataclass(frozen=True)
class Origin:
    """Dates of one rolling origin; all bounds are inclusive."""

    test_year: int
    window_start: pd.Timestamp  # 1 Jan of t-4 (the 2026 file starts in 2017, so 2020 has 3 years)
    window_end: pd.Timestamp  # 31 Dec of t-1: end of arm A's fitting window
    b_fit_end: pd.Timestamp  # 30 Jun of t-1: end of arm B's fitting window
    b_cal_start: pd.Timestamp  # 1 Jul of t-1
    b_es_start: pd.Timestamp  # 1 Apr of t-1: arm B's early-stopping months begin

    @property
    def b_es_fit_end(self) -> pd.Timestamp:
        """Last day of the rows arm B's early-stopping fit trains on."""
        return self.b_es_start - pd.Timedelta(days=1)

    def as_dict(self) -> dict[str, Any]:
        return {
            "test_year": self.test_year,
            "window": [str(self.window_start.date()), str(self.window_end.date())],
            "arm_b_fit": [str(self.window_start.date()), str(self.b_fit_end.date())],
            "arm_b_early_stopping": [str(self.b_es_start.date()), str(self.b_fit_end.date())],
            "arm_b_calibration": [str(self.b_cal_start.date()), str(self.window_end.date())],
            "test": [f"{self.test_year}-01-01", f"{self.test_year}-12-31"],
        }


def make_origin(test_year: int, cfg: dict[str, Any]) -> Origin:
    p = cfg["protocol"]
    b_cal_start = pd.Timestamp(
        year=test_year - 1, month=int(p["arm_b"]["calibration_start_month"]), day=1
    )
    return Origin(
        test_year=int(test_year),
        window_start=pd.Timestamp(year=test_year - int(p["window_years"]), month=1, day=1),
        window_end=pd.Timestamp(year=test_year - 1, month=12, day=31),
        b_fit_end=b_cal_start - pd.Timedelta(days=1),
        b_cal_start=b_cal_start,
        b_es_start=b_cal_start - pd.DateOffset(months=int(p["arm_b"]["early_stopping_months"])),
    )


def _dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(df[DATE])


def validated(df: pd.DataFrame) -> np.ndarray:
    """Algorithmic flag = 0 (PREREGISTRATION.md section 1)."""
    return ~df["sv_algo_outlier"].to_numpy(dtype=bool)


def _between(d: pd.DatetimeIndex, lo: pd.Timestamp, hi: pd.Timestamp) -> np.ndarray:
    return np.asarray((d >= lo) & (d <= hi))


def window_mask(df: pd.DataFrame, o: Origin) -> np.ndarray:
    return validated(df) & _between(_dates(df), o.window_start, o.window_end)


def split_purpose(name: str, o: Origin) -> str:
    """Purpose strings include the origin, so each origin draws its own random split."""
    return f"{name}/{o.test_year}"


def arm_a_masks(df: pd.DataFrame, o: Origin, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """PIN-grouped random split of the window: fit (with its early-stopping subset) and calibrate."""
    a = cfg["protocol"]["arm_a"]
    seed, bits = int(cfg["seed"]), int(cfg["splits"]["bucket_bits"])
    win = window_mask(df, o)
    buckets = df["pin_bucket"]
    cal_side = S.in_split(
        buckets,
        float(a["calibration_pin_share"]),
        seed,
        split_purpose("arm_a_calibration", o),
        bits,
    )
    es_side = S.in_split(
        buckets,
        float(a["early_stopping_pin_share"]),
        seed,
        split_purpose("arm_a_early_stopping", o),
        bits,
    )
    fit = win & ~cal_side
    return {"fit": fit, "es": fit & es_side, "cal": win & cal_side}


def arm_b_masks(df: pd.DataFrame, o: Origin) -> dict[str, np.ndarray]:
    """Time-ordered arm: fit through 30 June of t-1 (early stopping on its last 3 months), then
    calibrate on July-December of t-1."""
    v, d = validated(df), _dates(df)
    fit = v & _between(d, o.window_start, o.b_fit_end)
    return {
        "fit": fit,
        "es": fit & np.asarray(d >= o.b_es_start),
        "cal": v & _between(d, o.b_cal_start, o.window_end),
    }


def test_mask(df: pd.DataFrame, o: Origin) -> np.ndarray:
    """Every filtered sale of the test year (validated and flagged)."""
    return (df["sale_year"] == o.test_year).to_numpy()


def sigma_folds(df: pd.DataFrame, o: Origin, cfg: dict[str, Any]) -> np.ndarray:
    """PIN-grouped fold number (0..k-1) for sigma-hat's out-of-fold residuals."""
    k = int(cfg["sigma_model"]["folds"])
    u = S.bucket_values(
        df["pin_bucket"],
        int(cfg["seed"]),
        split_purpose("sigma_folds", o),
        int(cfg["splits"]["bucket_bits"]),
    )
    return np.minimum((u * k).astype(int), k - 1)


# ------------------------------------------------------------------------- features


def model_columns(kind: str = "full") -> list[str]:
    """The 113 whitelisted features, or the 25 of the basic model (R3)."""
    if kind == "full":
        return F.feature_columns()
    if kind == "basic":
        return list(F.spec()["basic_model"])
    raise ValueError(kind)


def category_levels(df: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[str]]:
    """Sorted distinct values of each categorical feature in the filtered file.

    A dictionary of codes (neighbourhoods, classes, districts), not an outcome: no price enters it.
    Using one dictionary for every origin keeps the category codes identical across models; a level
    that first appears after a model's window is simply unseen by that model.
    """
    return {c: sorted(map(str, df[c].dropna().astype("string").unique())) for c in cat_cols}


def _as_float(s: pd.Series) -> np.ndarray:
    if isinstance(s.dtype, pd.BooleanDtype) or s.dtype == bool:
        s = s.astype("Float64")
    return pd.to_numeric(s).astype("Float64").to_numpy(dtype="float64", na_value=np.nan)


def feature_frame(
    df: pd.DataFrame, columns: list[str], levels: dict[str, list[str]]
) -> pd.DataFrame:
    """Model matrix: categoricals as pandas categories with fixed levels, everything else float64."""
    data: dict[str, Any] = {}
    for c in columns:
        if c in levels:
            s = df[c].astype("string")
            s = s.where(s.isin(levels[c]))  # a value outside the dictionary becomes missing
            data[c] = pd.Categorical(s, categories=levels[c])
        else:
            data[c] = _as_float(df[c])
    return pd.DataFrame(data, index=df.index)


def log_price(df: pd.DataFrame) -> np.ndarray:
    return np.log(df[TARGET].to_numpy(dtype=float))


# ----------------------------------------------------------------------------- time


def epoch_days(dates: pd.DatetimeIndex | pd.Series) -> np.ndarray:
    return np.asarray((pd.DatetimeIndex(dates) - EPOCH).days, dtype=np.int64)


def time_day_offset(df: pd.DataFrame) -> int:
    """time_sale_day minus days since 1970-01-01; it must be one constant in the file."""
    off = np.unique(df[TIME_COL].to_numpy(dtype=float) - epoch_days(df[DATE]))
    if len(off) != 1 or not float(off[0]).is_integer():
        raise ValueError(f"time_sale_day is not a fixed shift of the sale date: {off[:5]}")
    return int(off[0])


def day_value(date: pd.Timestamp, offset: int) -> float:
    """The time_sale_day value of a calendar date."""
    return float((pd.Timestamp(date) - EPOCH).days + offset)


def forward_view(X: pd.DataFrame, end_value: float) -> pd.DataFrame:
    """Freeze time_sale_day at the fitting window's last day for rows after it."""
    t = X[TIME_COL].to_numpy(dtype=float)
    return X.assign(**{TIME_COL: np.minimum(t, end_value)})


def months_after(dates: pd.DatetimeIndex | pd.Series, end: pd.Timestamp) -> np.ndarray:
    """max(0, days after `end`) in months of 365.25/12 days."""
    days = np.asarray((pd.DatetimeIndex(dates) - pd.Timestamp(end)).days, dtype=float)
    return np.maximum(days, 0.0) / DAYS_PER_MONTH


def trend_correction(
    dates: pd.DatetimeIndex | pd.Series, end: pd.Timestamp, slope: float
) -> np.ndarray:
    """slope x max(0, months after the window end): zero for every in-window row."""
    return float(slope) * months_after(dates, end)


def month_index(dates: pd.DatetimeIndex | pd.Series, end: pd.Timestamp) -> np.ndarray:
    """Calendar month relative to the window end's month (0 = the last month, -1 the one before)."""
    d = pd.DatetimeIndex(dates)
    e = pd.Timestamp(end)
    return np.asarray(d.year * 12 + d.month - (e.year * 12 + e.month), dtype=int)


def trend_index(
    predict: Callable[[pd.DataFrame], np.ndarray],
    X_fit: pd.DataFrame,
    dates_fit: pd.DatetimeIndex | pd.Series,
    y_fit: np.ndarray,
    end: pd.Timestamp,
    end_value: float,
    months: int = 24,
) -> dict[str, Any]:
    """Quality-adjusted trend from fitting-portion rows of the last `months` months.

    For each row, the model's own time effect is yhat(x, actual day) - yhat(x, window-end day); the
    monthly medians get a Theil-Sen slope (log points per month). The raw monthly median of log price
    over the same rows gets a Theil-Sen slope too, as a check (it moves with which homes sell).
    """
    d = pd.DatetimeIndex(dates_fit)
    if len(d) and d.max() > pd.Timestamp(end):
        raise ValueError("trend rows must lie inside the fitting window (none after its end)")
    m = month_index(d, end)
    sel = m > -int(months)
    if sel.sum() == 0:
        raise ValueError("no fitting rows in the trend window")
    Xs = X_fit.loc[sel]
    effect = predict(Xs) - predict(Xs.assign(**{TIME_COL: float(end_value)}))
    frame = pd.DataFrame({"m": m[sel], "effect": effect, "y": np.asarray(y_fit)[sel]})
    g = frame.groupby("m", sort=True)
    med_effect, med_y, count = g["effect"].median(), g["y"].median(), g.size()
    x = med_effect.index.to_numpy(dtype=float)
    slope_qa = float(stats.theilslopes(med_effect.to_numpy(), x)[0]) if len(x) > 1 else 0.0
    slope_raw = float(stats.theilslopes(med_y.to_numpy(), x)[0]) if len(x) > 1 else 0.0
    return {
        "slope": slope_qa,
        "slope_raw_median_price": slope_raw,
        "months": int(len(x)),
        "rows": int(sel.sum()),
        "first_month_index": int(x.min()),
        "monthly_median_effect": [round(float(v), 6) for v in med_effect.to_numpy()],
        "monthly_median_log_price": [round(float(v), 6) for v in med_y.to_numpy()],
        "monthly_rows": [int(v) for v in count.to_numpy()],
    }


# ---------------------------------------------------------------------------- LightGBM


def lgb_params(
    settings: dict[str, Any],
    objective: str,
    cfg: dict[str, Any],
    alpha: float | None = None,
) -> dict[str, Any]:
    """LightGBM parameters: frozen (or grid) settings plus objective, threads and determinism."""
    p: dict[str, Any] = {
        "objective": objective,
        "num_threads": int(cfg["threads"]),
        "seed": int(cfg["seed"]),
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    p.update({k: settings[k] for k in sorted(settings)})
    if objective == "quantile":
        if alpha is None:
            raise ValueError("quantile models need alpha")
        p["alpha"] = float(alpha)
        p["metric"] = "quantile"
    elif objective == "regression":
        p["metric"] = "l2"
    else:
        raise ValueError(objective)
    return p


def _mask_digest(*masks: np.ndarray) -> str:
    h = hashlib.sha256()
    for m in masks:
        h.update(np.packbits(np.asarray(m, dtype=bool)).tobytes())
        h.update(b"|")
    return h.hexdigest()[:16]


def array_digest(values: np.ndarray) -> str:
    """Short hash of a float array (rounded to 12 decimals), for fit keys of derived targets."""
    return hashlib.sha256(np.round(np.asarray(values, dtype=float), 12).tobytes()).hexdigest()[:16]


def inputs_digest(
    X: pd.DataFrame,
    y: np.ndarray,
    dates: pd.DatetimeIndex | pd.Series,
    levels: dict[str, list[str]],
) -> str:
    """Content digest of what every fit reads: the feature matrix as built (values and dtypes),
    the category dictionary (whose order sets LightGBM's category codes), the log-price target and
    the sale dates, plus FEATURE_FRAME_VERSION. Part of every fit key, so a cached model is never
    reused after the interim data or the feature-matrix construction changes."""
    from avmcp.data import content_fingerprint

    h = hashlib.sha256(f"feature_frame_v{FEATURE_FRAME_VERSION}\n".encode())
    h.update(content_fingerprint(X, salted=()).encode())
    h.update(json.dumps(levels, sort_keys=True).encode())
    h.update(array_digest(y).encode())
    h.update(epoch_days(dates).tobytes())
    return h.hexdigest()[:20]


def fit_key(
    params: dict[str, Any], columns: list[str], *masks: np.ndarray, inputs: str, **extra: Any
) -> str:
    """Identifies a fit by its parameters, input columns, input content (`inputs_digest`), rows
    and any extra settings, so a cached model is reused only when all of them match."""
    blob = json.dumps(
        {
            "params": params,
            "columns": columns,
            "inputs": inputs,
            "feature_frame": FEATURE_FRAME_VERSION,
            "rows": _mask_digest(*masks),
            "extra": extra,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def fit_early_stopping_refit(
    X: pd.DataFrame,
    y: np.ndarray,
    fit: np.ndarray,
    es: np.ndarray,
    params: dict[str, Any],
    max_rounds: int,
    patience: int,
    es_view: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
):
    """Early stopping on `es` (a subset of `fit`) picks the rounds; then refit on all of `fit`."""
    import lightgbm as lgb

    if np.any(es & ~fit):
        raise ValueError("early-stopping rows must be part of the fitting portion")
    train = fit & ~es
    t0 = time.time()
    dtrain = lgb.Dataset(X.loc[train], y[train], free_raw_data=True)
    Xes = X.loc[es] if es_view is None else es_view(X.loc[es])
    dvalid = lgb.Dataset(Xes, y[es], reference=dtrain, free_raw_data=True)
    probe = lgb.train(
        params,
        dtrain,
        num_boost_round=int(max_rounds),
        valid_sets=[dvalid],
        valid_names=["es"],
        callbacks=[lgb.early_stopping(int(patience), first_metric_only=True, verbose=False)],
    )
    best = int(probe.best_iteration) or int(probe.current_iteration())
    es_score = float(next(iter(probe.best_score["es"].values())))
    t1 = time.time()
    booster = fit_fixed_rounds(X, y, fit, params, best)
    info = {
        "best_iteration": best,
        "hit_max_rounds": bool(best >= int(max_rounds)),
        "es_metric": params.get("metric"),
        "es_score": es_score,
        "rows_fit": int(fit.sum()),
        "rows_early_stopping": int(es.sum()),
        "seconds_early_stopping": round(t1 - t0, 1),
        "seconds_refit": round(time.time() - t1, 1),
    }
    return booster, info


def fit_fixed_rounds(X: pd.DataFrame, y: np.ndarray, rows: np.ndarray, params: dict, rounds: int):
    import lightgbm as lgb

    data = lgb.Dataset(X.loc[rows], y[rows], free_raw_data=True)
    return lgb.train(params, data, num_boost_round=int(rounds))


def check_and_save(booster, path: Path, sidecar: dict[str, Any]) -> None:
    """Check the inputs against the whitelist (leakage guards 3 and 5), then save as LightGBM text
    with a JSON sidecar (rounds, rows, trend). data/models holds nothing else."""
    F.check_model_features(
        booster.feature_name(), extra_allowed=tuple(sidecar.get("extra_allowed", ()))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    booster.save_model(str(tmp))
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=1, default=str) + "\n")


def load_cached(path: Path, key: str):
    """The saved booster and sidecar if both exist and the sidecar's key matches, else None."""
    import lightgbm as lgb

    side = path.with_suffix(".json")
    if not (path.exists() and side.exists()):
        return None
    meta = json.loads(side.read_text())
    if meta.get("key") != key:
        return None
    return lgb.Booster(model_file=str(path)), meta


def predict(booster, X: pd.DataFrame, threads: int) -> np.ndarray:
    return np.asarray(booster.predict(X, num_threads=int(threads)), dtype=float)


# ------------------------------------------------------------------------------ frozen


def load_frozen() -> dict[str, Any]:
    """configs/frozen.yaml, written by `make tune`; raises if tuning has not run."""
    import yaml

    if not FROZEN_PATH.exists():
        raise FileNotFoundError("configs/frozen.yaml is missing; run `make tune` first")
    with open(FROZEN_PATH) as f:
        return yaml.safe_load(f)


def grid_configs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Every combination of the grid, learning rate 0.05 first, so that the pre-registered fallback
    (learning rate fixed at 0.05 if the grid runs past two hours) never discards finished fits."""
    import itertools

    grid = cfg["point_model"]["grid"]
    keys = sorted(grid)
    combos = [
        dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(grid[k] for k in keys))
    ]
    fallback = float(cfg["point_model"]["grid_fallback_learning_rate"])
    return sorted(
        combos, key=lambda c: (c["learning_rate"] != fallback, json.dumps(c, sort_keys=True))
    )


def config_name(c: dict[str, Any]) -> str:
    return (
        f"nl{c['num_leaves']}_lr{c['learning_rate']}_md{c['min_data_in_leaf']}"
        f"_ff{c['feature_fraction']}_l2{c['lambda_l2']}"
    )
