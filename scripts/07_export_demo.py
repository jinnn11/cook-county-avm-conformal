"""Data for the static demo in docs/ (spec section 10): aggregates and synthetic profiles only.

    uv run python scripts/07_export_demo.py      # `make demo`; needs data/interim and data/models

docs/data/coverage.json feeds tab 1, "Coverage explorer". It holds, for validated test sales,
every method x test year (or pooled) x grouping cell of results/coverage_grid.json: coverage with
its 95% block-bootstrap interval, the shares of sales below and above the interval, and the median
relative width. A group with fewer than 300 test sales in the chosen year is left out (only the
number of hidden groups is kept), so no small cell can point to a single sale.

docs/data/profiles.json feeds tab 2, "Typical-home intervals": 342 synthetic profiles, 38
townships x 3 size bands x 3 age bands. The pool is the township's recent single-family sales:
validated sales in the CCAO's single-family modeling group inside the 2025 origin's training
window (2021-2024; every township has at least 300). The size band is the 25th, 50th or 75th
percentile of building square footage in the pool, the age band the 25th, 50th or 75th percentile
of year built, and every other feature is the pool's median (numbers) or mode (categories), so a
profile is a composite, not a home. Each profile is scored with the 2025-origin models as a sale on
1 July 2025, exactly like a 2025 test sale on that day (time frozen at each arm's window end, then
the trend correction). The file also holds each method's 2025 calibration from
results/intervals.json and the rule that turns them into an interval; docs/app.js applies the
rule in the browser. Before writing, the script checks that its scoring path reproduces the saved
2025 test predictions and that the rules reproduce the saved 2025 test intervals.
"""

from __future__ import annotations

import json
from typing import Any

from avmcp.config import DATA_DIR, RESULTS_DIR, ROOT, cap_threads, load_config

cap_threads()

import lightgbm as lgb
import numpy as np
import pandas as pd

from avmcp import data as D
from avmcp import features as F
from avmcp import groups as G
from avmcp import point as P

DOCS_DATA = ROOT / "docs" / "data"
MIN_N = 300  # spec 10: groups with fewer test sales are hidden
ORIGIN = 2025
VALUATION = pd.Timestamp("2025-07-01")
PERIODS = ("pooled", "2021", "2022", "2023", "2024", "2025")
GROUPINGS = {
    "decile": "Predicted-price decile",
    "township": "Township",
    "income": "Tract income quintile",
    "class_group": "Class group",
    "repeat": "Repeat-sale status",
}
SIZE_BANDS = (("smaller", 0.25), ("typical", 0.50), ("larger", 0.75))  # building square feet
AGE_BANDS = (("older", 0.25), ("typical", 0.50), ("newer", 0.75))  # year built
POOL_GROUP = "SF"  # the CCAO's single-family (and townhome) modeling group
# How each method turns its calibration into an interval in log price (scripts/03_intervals.py):
# centre "a" or "b" is arm A's or arm B's trend-corrected prediction.
RULES: dict[str, dict[str, str]] = {
    "scp_a": {"rule": "symmetric", "centre": "a"},
    "scp_b": {"rule": "symmetric", "centre": "b"},
    "cqr_b": {"rule": "cqr", "centre": "b"},
    "mcp_dec": {"rule": "by_decile", "centre": "b"},
    "aci_dec": {"rule": "by_decile", "centre": "b"},
    "tcp": {"rule": "symmetric", "centre": "a"},
    "ncp_b": {"rule": "normalized", "centre": "b"},
    "mcqr_dec": {"rule": "cqr_by_decile", "centre": "b"},
}
MODELS = (("full_a", "a"), ("full_b", "b"), ("q05_b", "b"), ("q95_b", "b"), ("sigma_b", "b"))


def load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / name).read_text())


def write(name: str, obj: dict[str, Any]) -> None:
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    (DOCS_DATA / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote docs/data/{name}")


# ---------------------------------------------------------------------- tab 1: coverage


def group_label(grouping: str, group: str, k: int, names: dict[str, str]) -> str:
    if grouping == "decile":
        return {"1": "1 (cheapest)", str(k): f"{k} (priciest)"}.get(group, group)
    if grouping == "township":
        return names[group]
    if grouping == "income" and group.startswith("quintile "):
        q = group.split()[1]
        return {"1": "Q1 (lowest income)", "5": "Q5 (highest income)"}.get(q, f"Q{q}")
    return group


def coverage_export(grid: dict[str, Any], names: dict[str, str], methods: list[str]) -> dict:
    k = len(grid["methods"][methods[0]]["validated"]["decile"]["pooled"])
    cells: dict[str, Any] = {}
    shown = hidden_total = 0
    for m in methods:
        cells[m] = {}
        for period in PERIODS:
            cells[m][period] = {}
            for gk in GROUPINGS:
                rows, hidden = [], 0
                for c in grid["methods"][m]["validated"][gk][period]:
                    if c["n"] < MIN_N or "coverage" not in c:
                        hidden += int(c["n"] > 0)
                        continue
                    rows.append(
                        {
                            "group": group_label(gk, c["group"], k, names),
                            "n": c["n"],
                            "coverage": c["coverage"],
                            "ci": c["coverage_ci"],
                            "below": c["below"],
                            "above": c["above"],
                            "width": c["median_rel_width"],
                        }
                    )
                if gk == "township":
                    rows.sort(key=lambda r: r["group"])
                cells[m][period][gk] = {"rows": rows, "hidden": hidden}
                shown += len(rows)
                hidden_total += hidden
    print(f"coverage: {shown:,} cells shown, {hidden_total:,} hidden (fewer than {MIN_N} sales)")
    return {
        "note": (
            "Coverage of 90% intervals on validated test sales by group, from "
            "results/coverage_grid.json (scripts/07_export_demo.py). coverage, ci (95% paired "
            "block-bootstrap interval, neighbourhood x month blocks), below and above (shares of "
            "sales under and over the interval) and width (median interval width as a share of "
            "the predicted price). Groups with fewer than min_n test sales in the period are left "
            "out; hidden counts them."
        ),
        "alpha": grid["alpha"],
        "min_n": MIN_N,
        "methods": [{"key": m, "label": grid["methods"][m]["label"]} for m in methods],
        "periods": list(PERIODS),
        "groupings": [{"key": g, "label": lab} for g, lab in GROUPINGS.items()],
        "cells": cells,
    }


# --------------------------------------------------------------------- tab 2: profiles


def typical(values: pd.Series, categorical: bool) -> Any:
    """The pool's mode (categories; missing counts as a value; ties go to the first in sort
    order) or median (numbers; rounded for integer-valued features; missing if half the pool
    is missing)."""
    if categorical:
        s = values.astype("string").fillna("<NA>")
        counts = s.value_counts()
        top = sorted(counts.index[counts == counts.max()])[0]
        return None if top == "<NA>" else top
    x = P._as_float(values)
    ok = x[~np.isnan(x)]
    if len(ok) == 0 or len(ok) < 0.5 * len(x):
        return np.nan
    med = float(np.median(ok))
    return float(np.round(med)) if np.all(ok == np.round(ok)) else med


def valuation_time_features(df: pd.DataFrame, cols: list[str], cats: set[str]) -> dict[str, Any]:
    """The calendar features of a sale on VALUATION, read off the sales of that day (all equal)."""
    tcols = [c for c in cols if c.startswith("time_")]
    day = df.loc[pd.DatetimeIndex(df[P.DATE]) == VALUATION, tcols]
    if day.empty:
        raise SystemExit(f"no sale on {VALUATION.date()} to read the calendar features from")
    out: dict[str, Any] = {}
    for c in tcols:
        vals = day[c].astype("string").unique()
        if len(vals) != 1:
            raise AssertionError(f"{c} differs between sales on {VALUATION.date()}")
        out[c] = str(vals[0]) if c in cats else float(P._as_float(day[c])[0])
    return out


def build_profiles(df: pd.DataFrame, cats: set[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Feature rows of the 342 synthetic profiles (model columns plus township, size, age)."""
    cols = P.model_columns("full")
    o = P.make_origin(ORIGIN, load_config())
    d = pd.DatetimeIndex(df[P.DATE])
    pool = (
        P.validated(df)
        & np.asarray((d >= o.window_start) & (d <= o.window_end))
        & (df["meta_modeling_group"].astype("string") == POOL_GROUP).to_numpy(dtype=bool)
    )
    when = valuation_time_features(df, cols, cats)
    twp = df["meta_township_code"].astype("string")
    rows, sizes = [], []
    for code in sorted(twp[pool].unique()):
        sub = df.loc[pool & (twp == code).to_numpy(dtype=bool)]
        sizes.append(len(sub))
        base = {c: typical(sub[c], c in cats) for c in cols}
        base.update(when)
        sf = np.quantile(
            sub["char_bldg_sf"].dropna().to_numpy(dtype=float), [q for _, q in SIZE_BANDS]
        )
        yb = np.quantile(
            sub["char_yrblt"].dropna().to_numpy(dtype=float), [q for _, q in AGE_BANDS]
        )
        for (size, _), sqft in zip(SIZE_BANDS, sf, strict=True):
            for (age, _), year in zip(AGE_BANDS, yb, strict=True):
                r = dict(base)
                r["char_bldg_sf"] = float(10 * np.round(sqft / 10))
                r["char_yrblt"] = float(np.round(year))
                r.update({"_township": str(code), "_size": size, "_age": age})
                rows.append(r)
    prof = pd.DataFrame(rows)
    info = {
        "pool": (
            f"validated {POOL_GROUP} (single-family) sales in the 2025 origin's training window, "
            f"{o.window_start.date()} to {o.window_end.date()}"
        ),
        "pool_sales": int(pool.sum()),
        "pool_min_per_township": int(min(sizes)),
    }
    if info["pool_min_per_township"] < MIN_N:
        raise AssertionError("a township's profile pool has fewer than 300 sales")
    return prof, info


def score(X: pd.DataFrame, dates: pd.DatetimeIndex, offset: int) -> dict[str, np.ndarray]:
    """2025-origin predictions in log price, as scripts/02_point_models.py writes them."""
    cfg = load_config()
    o = P.make_origin(ORIGIN, cfg)
    folder = P.MODEL_DIR / f"origin_{ORIGIN}"
    side_b = json.loads((folder / "full_b.json").read_text())
    out: dict[str, np.ndarray] = {}
    for name, arm in MODELS:
        side = json.loads((folder / f"{name}.json").read_text())
        booster = lgb.Booster(model_file=str(folder / f"{name}.txt"))
        end = o.window_end if arm == "a" else o.b_fit_end
        raw = P.predict(booster, P.forward_view(X, P.day_value(end, offset)), cfg["threads"])
        if name == "sigma_b":
            out[name] = np.maximum(raw, side["floor"])
            continue
        slope = side["trend"]["slope"] if "trend" in side else side_b["trend"]["slope"]
        out[name] = raw + P.trend_correction(dates, end, slope)
    return out


def calibration(iv: dict[str, Any], methods: list[str]) -> dict[str, Any]:
    """Each method's 2025 calibration, as the interval rule needs it (ACI-dec: July's quantile)."""
    o = iv["origins"][str(ORIGIN)]["methods"]
    out: dict[str, Any] = {}
    for m in methods:
        rule = RULES[m]["rule"]
        if m == "aci_dec":
            paths = sorted(o[m]["paths"], key=lambda p: p["decile"])
            out[m] = {"q_by_decile": [p["q"][VALUATION.month - 1] for p in paths]}
        elif rule in ("by_decile", "cqr_by_decile"):
            out[m] = {"q_by_decile": o[m]["q_by_decile"]}
        else:
            out[m] = {"q": o[m]["q"]}
    return out


def log_bounds(
    m: str,
    cal: dict[str, Any],
    a: np.ndarray,
    b: np.ndarray,
    qlo: np.ndarray,
    qhi: np.ndarray,
    sigma: np.ndarray,
    decile: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The interval rule of RULES in numpy (docs/app.js applies the same rule)."""
    rule, centre = RULES[m]["rule"], a if RULES[m]["centre"] == "a" else b
    if rule == "symmetric":
        return centre - cal["q"], centre + cal["q"]
    if rule == "normalized":
        return centre - cal["q"] * sigma, centre + cal["q"] * sigma
    lo, hi = np.minimum(qlo, qhi), np.maximum(qlo, qhi)
    if rule == "cqr":
        return lo - cal["q"], hi + cal["q"]
    q = np.asarray(cal["q_by_decile"], dtype=float)[decile - 1]
    if rule == "by_decile":
        return centre - q, centre + q
    if rule == "cqr_by_decile":
        return lo - q, hi + q
    raise ValueError(rule)


def check_scoring(df: pd.DataFrame, X_all: pd.DataFrame, offset: int) -> None:
    """The scoring path reproduces the saved 2025 test predictions (data/predictions)."""
    pr = pd.read_parquet(P.PRED_DIR / f"origin_{ORIGIN}.parquet")
    pr = pr.loc[pr["in_test"]]
    ids = pr["row_id"].to_numpy()
    got = score(X_all.iloc[ids], pd.DatetimeIndex(df[P.DATE].iloc[ids]), offset)
    for name, _ in MODELS:
        err = float(np.max(np.abs(got[name] - pr[name].to_numpy(dtype=float))))
        if err > 1e-9:
            raise AssertionError(f"{name}: scoring differs from data/predictions by {err:.2e}")
    print(f"scoring check: {len(ids):,} 2025 test sales reproduce data/predictions exactly")


def check_rules(iv: dict[str, Any], methods: list[str]) -> None:
    """The rules, fed the 2025 calibration from results/intervals.json, reproduce the saved
    2025 test intervals (data/intervals) up to the 6-decimal rounding of results/."""
    pr = pd.read_parquet(P.PRED_DIR / f"origin_{ORIGIN}.parquet").set_index("row_id")
    ints = pd.read_parquet(DATA_DIR / "intervals" / f"origin_{ORIGIN}.parquet")
    p = pr.loc[ints["row_id"].to_numpy()]
    dec = ints["decile"].to_numpy(dtype=int)
    o = iv["origins"][str(ORIGIN)]["methods"]
    for m in methods:
        cal = calibration(iv, [m])[m]
        if m == "aci_dec":  # each sale gets its own month's quantile (the demo uses July's)
            paths = sorted(o[m]["paths"], key=lambda x: x["decile"])
            q = np.array([pt["q"] for pt in paths], dtype=float)  # decile x month
            qrow = q[dec - 1, ints["month"].to_numpy(dtype=int) - 1]
            lo, hi = p["full_b"].to_numpy() - qrow, p["full_b"].to_numpy() + qrow
        else:
            lo, hi = log_bounds(
                m,
                cal,
                p["full_a"].to_numpy(),
                p["full_b"].to_numpy(),
                p["q05_b"].to_numpy(),
                p["q95_b"].to_numpy(),
                p["sigma_b"].to_numpy(),
                dec,
            )
        err = max(
            float(np.max(np.abs(lo - ints[f"{m}_lo"].to_numpy()))),
            float(np.max(np.abs(hi - ints[f"{m}_hi"].to_numpy()))),
        )
        if err > 1e-5:
            raise AssertionError(f"{m}: rule differs from data/intervals by {err:.2e}")
    print(f"rule check: {len(ints):,} 2025 test intervals reproduced for {len(methods)} methods")


def profiles_export(grid: dict[str, Any], names: dict[str, str], methods: list[str]) -> dict:
    cols = P.model_columns("full")
    df = D.load_sales(2026, columns=cols + P.BASE_COLUMNS)
    cat_list = F.categorical_features(F.load_upstream_schema(2026))
    levels = P.category_levels(df, cat_list)  # the same dictionary the models were fitted with
    cats = set(cat_list)
    offset = P.time_day_offset(df)
    check_scoring(df, P.feature_frame(df, cols, levels), offset)
    iv = load("intervals.json")
    check_rules(iv, methods)

    prof, info = build_profiles(df, cats)
    X = P.feature_frame(prof, cols, levels)
    pred = score(X, pd.DatetimeIndex([VALUATION] * len(prof)), offset)
    pr = pd.read_parquet(P.PRED_DIR / f"origin_{ORIGIN}.parquet")
    cuts = G.decile_cuts(pr.loc[pr["in_cal_b"], "full_b"].to_numpy(dtype=float))
    saved = np.asarray(iv["origins"][str(ORIGIN)]["decile_cuts_log"], dtype=float)
    if float(np.max(np.abs(cuts - saved))) > 1e-6:
        raise AssertionError("decile cut points differ from results/intervals.json")
    decile = G.assign(pred["full_b"], cuts) + 1

    records = []
    for i, r in prof.reset_index(drop=True).iterrows():
        records.append(
            {
                "township": r["_township"],
                "size": r["_size"],
                "age": r["_age"],
                "bldg_sf": int(r["char_bldg_sf"]),
                "year_built": int(r["char_yrblt"]),
                "pred": {
                    "a": round(float(pred["full_a"][i]), 6),
                    "b": round(float(pred["full_b"][i]), 6),
                    "q05": round(float(pred["q05_b"][i]), 6),
                    "q95": round(float(pred["q95_b"][i]), 6),
                    "sigma": round(float(pred["sigma_b"][i]), 6),
                },
                "decile": int(decile[i]),
            }
        )
    for r in records:  # deciles from the rounded predictions agree with the exact ones
        if int(G.assign(np.array([r["pred"]["b"]]), saved)[0]) + 1 != r["decile"]:
            raise AssertionError("a profile sits on a decile cut point after rounding")
    twps = sorted({r["township"] for r in records}, key=lambda c: names[c])
    print(
        f"profiles: {len(records)} ({len(twps)} townships x {len(SIZE_BANDS)} sizes x "
        f"{len(AGE_BANDS)} ages); pool {info['pool_sales']:,} sales, at least "
        f"{info['pool_min_per_township']:,} per township"
    )
    return {
        "note": (
            "Synthetic profiles, not homes: for each township, the 25th/50th/75th percentile of "
            "building square feet (size) and of year built (age) among its recent single-family "
            "sales, with every other feature at the pool's median or mode. Each is scored with "
            "the 2025-origin models as a sale on valuation_date. pred holds log-price predictions "
            "(a: arm A model, b: arm B model, q05/q95: arm B's quantile models, all trend-corrected; "
            "sigma: arm B's scale model); calibration holds each method's 2025 quantile(s) from "
            "results/intervals.json (ACI-dec: the valuation month's); rules say how an interval "
            "is built in log price. Written by scripts/07_export_demo.py."
        ),
        "origin": ORIGIN,
        "valuation_date": str(VALUATION.date()),
        "alpha": grid["alpha"],
        **info,
        "size_bands": [{"key": k, "quantile": q} for k, q in SIZE_BANDS],
        "age_bands": [{"key": k, "quantile": q} for k, q in AGE_BANDS],
        "townships": [{"code": c, "name": names[c]} for c in twps],
        "methods": [{"key": m, "label": grid["methods"][m]["label"], **RULES[m]} for m in methods],
        "calibration": calibration(iv, methods),
        "decile_cuts_log": iv["origins"][str(ORIGIN)]["decile_cuts_log"],
        "profiles": records,
    }


def main() -> int:
    h = load("headline.json")
    grid = load("coverage_grid.json")
    names = load("secondary.json")["township_names"]
    if list(names.values()) != grid["township_names"]:
        raise AssertionError("township names differ between secondary.json and coverage_grid.json")
    methods = [c["method"] for c in h["H2"]["candidates"]]
    write("coverage.json", coverage_export(grid, names, methods))
    write("profiles.json", profiles_export(grid, names, methods))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
