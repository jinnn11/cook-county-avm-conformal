"""Must-have robustness checks R1, R2, R3, R4, R5, R8, R11 and R12 (spec section 8;
PREREGISTRATION.md section 7 and Amendment 2).

    uv run python scripts/05_robustness.py --fit   # R5 and R11 point models (about 8 minutes)
    uv run python scripts/05_robustness.py         # every must-have check -> results/robustness/

--fit fits the only new models the must-have checks need, with the frozen LightGBM settings:
- R5: arm A with a naive row-level random split of the window (20% calibration, then a row-level
  10% of the fitting portion for early stopping) drawn from the salt-free `doc_bucket`, so two
  sales of the same home can sit on both sides; one model per test year.
- R11: arms A and B with the 22 `acs5_*` columns as joined added to the 113 whitelisted features
  (same splits as the primary arms); two models per test year.
Models go to data/models/r5/ and data/models/r11/ (LightGBM text plus JSON sidecars; the R11 paths
contain "r11", which is how the whitelist test admits their acs5_* inputs), predictions to
data/robustness/ (git-ignored). A fit whose key matches a saved model is loaded instead.

The default run reads data/predictions, data/intervals and the R5/R11 predictions, rebuilds the
intervals of each variant with `build()` from scripts/03_intervals.py, and scores every variant on
the same test sales with one 500-replicate paired block bootstrap (R1 = H3 uses the primary
2,000-replicate draws, as H3 does). It writes results/robustness/<id>.json for each check and
results/robustness/summary.json, which says for each pre-registered conclusion whether it holds
under each check.
"""

from __future__ import annotations

import argparse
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
        "features": "full+acs5" if extra_allowed else "full",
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


def run_fit(cfg: dict[str, Any], years: list[int]) -> None:
    pm_script = _load_script("point_models_script", "02_point_models.py")
    t0 = time.time()
    data = pm_script.Data(cfg)
    extra = D.load_sales(2026, columns=["doc_bucket", "pin_id", *F.acs_columns()])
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
}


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


def run_robust(cfg: dict[str, Any], tier: str) -> None:
    if tier != "must":
        raise SystemExit("only the must-have checks are written (ROBUST=all adds nothing yet)")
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

    def variant(cid: str, columns: dict[str, str], frames_from=None, note: str = "") -> None:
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
        pr = preds[t]
        prim_cols = ["row_id", "in_cal_b", "full_b", "q05_b", "q95_b", "sigma_b"]
        fr = r5.merge(pr[prim_cols], on="row_id", how="left")
        fr["in_cal_b"] = fr["in_cal_b"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        cal_b_rows = pr[pr["in_cal_b"] & ~pr["row_id"].isin(r5["row_id"])]
        fr = pd.concat(
            [
                fr,
                cal_b_rows.assign(
                    in_cal_r5=False,
                    in_fit_r5=False,
                    home_in_fit_r5=False,
                    r5_a=np.nan,
                    r5_a_raw=np.nan,
                )[fr.columns],
            ],
            ignore_index=True,
        )
        fr = fr.sort_values("row_id", kind="stable").reset_index(drop=True)
        fr["in_cal_a"] = fr["in_cal_r5"].astype(bool)
        fr["in_cal_b"] = fr["in_cal_b"].astype(bool)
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
    ev.update_runtime("robust", {"seconds": round(time.time() - t0, 1)})
    log(f"robustness done in {time.time() - t0:.0f} s")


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
        run_fit(cfg, years)
        return 0
    run_robust(cfg, args.tier)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
