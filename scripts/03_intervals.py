"""Conformal intervals on the rolling origins (spec section 6.3; PREREGISTRATION.md section 3).

    uv run python scripts/03_intervals.py --tune   # part of `make tune`: ACI gamma and TCP rho
    uv run python scripts/03_intervals.py          # `make intervals`: every method for 2021-2025

--tune reads only data/predictions/origin_2020.parquet: the 2020 origin's arm A and arm B
calibration rows (2017-2019) and the 2020 sales, which play the test year. It builds ACI-dec for
each gamma and TCP for each rho in the registered grids, scores them on validated 2020 sales and
applies the registered rule (PREREGISTRATION.md 2.2): among the values whose worst-decile coverage
is at least 88%, the one with the smallest median relative width; if none reaches 88%, the one with
the highest worst-decile coverage (ties go to the narrower). The choice is written to the conformal
block of configs/frozen.yaml and the scores to results/tuning_conformal.json. 2020 is a tuning
origin and is never reported as a result.

The default run needs the frozen gamma and rho. For each test year it reads
data/predictions/origin_<t>.parquet and builds, at alpha = 0.10, the must-have methods (SCP-A,
SCP-B, CQR-B, MCP-dec, ACI-dec, TCP) and the next-tier methods (NCP-B, MCQR-dec). It writes
data/intervals/origin_<t>.parquet (git-ignored; one row per test sale, validated or flagged: the
reference decile, both centres and each method's lower and upper bound in log price),
results/intervals.json (calibration sizes, quantiles, ACI paths) and results/coverage_first.json,
the first coverage table on validated test sales: point estimates only, without the block
bootstrap, robustness checks or flagged sales, which come later (scripts/04_evaluate.py and
scripts/05_robustness.py).
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from avmcp.config import DATA_DIR, RESULTS_DIR, cap_threads, load_config

cap_threads()

import numpy as np
import pandas as pd
import yaml

from avmcp import conformal as C
from avmcp import groups as G
from avmcp import metrics as M
from avmcp import point as P

INTERVAL_DIR = DATA_DIR / "intervals"
MUST = ("scp_a", "scp_b", "cqr_b", "mcp_dec", "aci_dec", "tcp")
NEXT = ("ncp_b", "mcqr_dec")
LABELS = {
    "scp_a": "SCP-A",
    "scp_b": "SCP-B",
    "cqr_b": "CQR-B",
    "mcp_dec": "MCP-dec",
    "aci_dec": "ACI-dec",
    "tcp": "TCP",
    "ncp_b": "NCP-B",
    "mcqr_dec": "MCQR-dec",
}
ARM_A_METHODS = ("scp_a", "tcp")  # centred on arm A's prediction; every other method on arm B's
CQR_METHODS = ("cqr_b", "mcqr_dec")  # built on arm B's 5% and 95% quantile models
# Prediction columns of the primary variant (trend-corrected, full model). The robustness
# variants (R2 without the trend correction, R3 with the basic model) swap these columns. The
# reference that defines the price deciles stays arm B's trend-corrected full-model prediction.
PRIMARY_COLUMNS = {
    "a": "full_a",
    "b": "full_b",
    "qlo": "q05_b",
    "qhi": "q95_b",
    "sigma": "sigma_b",
    "ref": "full_b",
}


def variant_columns(**swap: str) -> dict[str, str]:
    """PRIMARY_COLUMNS with some prediction columns swapped. The decile reference cannot be
    swapped, so every variant is grouped exactly like the primary run."""
    if "ref" in swap:
        raise ValueError("the decile reference stays arm B's trend-corrected full-model prediction")
    unknown = set(swap) - set(PRIMARY_COLUMNS)
    if unknown:
        raise ValueError(f"unknown prediction roles: {sorted(unknown)}")
    return {**PRIMARY_COLUMNS, **swap}


# R2: no trend correction on any prediction (sigma-hat never had one: it is a scale).
R2_COLUMNS = variant_columns(a="full_a_raw", b="full_b_raw", qlo="q05_b_raw", qhi="q95_b_raw")
# R3: the basic 25-feature point models. Only the point predictions change; the quantile and
# sigma-hat models exist for the full feature set only, so CQR-B and MCQR-dec are unchanged.
R3_COLUMNS = variant_columns(a="basic_a", b="basic_b")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def center_column(method: str) -> str:
    return "center_a" if method in ARM_A_METHODS else "center_b"


# ------------------------------------------------------------------------------ build


def quantile_spread_by_decile(
    spread: np.ndarray, decile: np.ndarray, validated: np.ndarray, k: int
) -> list[float | None]:
    """Median spread of the quantile models (q95 - q05 in log points, before the conformal
    correction) over validated test sales, per decile (index 0 = cheapest); None for a decile
    without validated test sales."""
    out: list[float | None] = []
    for j in range(k):
        sel = (decile == j) & validated
        out.append(float(np.median(spread[sel])) if sel.any() else None)
    return out


def build(
    pr: pd.DataFrame,
    test_year: int,
    cfg: dict[str, Any],
    methods: tuple[str, ...],
    alpha: float,
    gamma: float | None = None,
    rho: float | None = None,
    columns: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Intervals for every test-year row of one origin, and what each method calibrated."""
    cols = PRIMARY_COLUMNS if columns is None else columns
    k = int(cfg["groups"]["price_deciles"])
    aci_cfg = cfg["conformal"]["aci"]
    cal_a = pr["in_cal_a"].to_numpy(dtype=bool)
    cal_b = pr["in_cal_b"].to_numpy(dtype=bool)
    test = pr["in_test"].to_numpy(dtype=bool)
    if not pr.loc[cal_a | cal_b, "validated"].all():
        raise AssertionError("calibration rows must be validated sales")
    dates = pd.DatetimeIndex(pr["sale_date"])
    if (dates[test].year != test_year).any() or dates[cal_a | cal_b].max() >= pd.Timestamp(
        year=test_year, month=1, day=1
    ):
        raise AssertionError("calibration rows must precede the test year")
    y = pr["y"].to_numpy(dtype=float)
    ya, yb = pr[cols["a"]].to_numpy(dtype=float), pr[cols["b"]].to_numpy(dtype=float)
    cuts = G.decile_cuts(pr.loc[cal_b, cols["ref"]].to_numpy(dtype=float), k)
    dec = G.assign(pr[cols["ref"]].to_numpy(dtype=float), cuts)  # 0 = cheapest
    month = dates.month.to_numpy()
    validated = pr["validated"].to_numpy(dtype=bool)

    out = pd.DataFrame(
        {
            "row_id": pr["row_id"].to_numpy()[test],
            "sale_date": dates[test],
            "month": month[test],
            "validated": validated[test],
            "y": y[test],
            "decile": dec[test] + 1,
            "center_a": ya[test],
            "center_b": yb[test],
        }
    )
    yt, at, bt, dt, mt, vt = y[test], ya[test], yb[test], dec[test], month[test], validated[test]
    s_a = C.abs_scores(y[cal_a], ya[cal_a])
    s_b = C.abs_scores(y[cal_b], yb[cal_b])
    dec_b = dec[cal_b]
    meta: dict[str, Any] = {
        "test_year": int(test_year),
        "alpha": float(alpha),
        "n_cal_a": int(cal_a.sum()),
        "n_cal_b": int(cal_b.sum()),
        "n_test": int(test.sum()),
        "n_test_validated": int(vt.sum()),
        "decile_cuts_log": [float(c) for c in cuts],
        "n_cal_b_by_decile": np.bincount(dec_b, minlength=k).tolist(),
        "methods": {},
    }
    for m in methods:
        info: dict[str, Any] = {"label": LABELS[m]}
        if m == "scp_a":
            q = C.conformal_quantile(s_a, alpha)
            lo, hi = at - q, at + q
            info.update(n_cal=len(s_a), q=q)
        elif m == "scp_b":
            q = C.conformal_quantile(s_b, alpha)
            lo, hi = bt - q, bt + q
            info.update(n_cal=len(s_b), q=q)
        elif m == "tcp":
            if rho is None:
                raise ValueError("TCP needs rho")
            last = P.make_origin(test_year, cfg).window_end
            w = C.tcp_weights(dates[cal_a], last, rho)
            q = C.weighted_quantile(s_a, w, alpha, test_weight=1.0)
            lo, hi = at - q, at + q
            info.update(n_cal=len(s_a), rho=rho, q=q, effective_n=C.effective_size(w))
        elif m in ("cqr_b", "mcqr_dec"):
            qlo, qhi = pr[cols["qlo"]].to_numpy(dtype=float), pr[cols["qhi"]].to_numpy(dtype=float)
            s = C.cqr_scores(y[cal_b], qlo[cal_b], qhi[cal_b])
            lo_t, hi_t = C.cqr_bounds(qlo[test], qhi[test])
            # the quantile models' own interval, before the conformal correction (decision 63)
            out["cqr_qlo"], out["cqr_qhi"] = lo_t, hi_t
            info.update(
                n_cal=len(s),
                crossing_share_cal=float(np.mean(qlo[cal_b] > qhi[cal_b])),
                crossing_share_test=float(np.mean(qlo[test] > qhi[test])),
                median_quantile_spread_by_decile=quantile_spread_by_decile(hi_t - lo_t, dt, vt, k),
            )
            if m == "cqr_b":
                q = C.conformal_quantile(s, alpha)
                lo, hi = lo_t - q, hi_t + q
                info["q"] = q
            else:
                qd = C.mondrian_quantiles(s, dec_b, k, alpha)
                lo, hi = lo_t - qd[dt], hi_t + qd[dt]
                info["q_by_decile"] = qd.tolist()
        elif m == "mcp_dec":
            qd = C.mondrian_quantiles(s_b, dec_b, k, alpha)
            lo, hi = bt - qd[dt], bt + qd[dt]
            info.update(n_cal=len(s_b), q_by_decile=qd.tolist())
        elif m == "ncp_b":
            sig = pr[cols["sigma"]].to_numpy(dtype=float)
            s = C.normalized_scores(y[cal_b], yb[cal_b], sig[cal_b])
            q = C.conformal_quantile(s, alpha)
            lo, hi = bt - q * sig[test], bt + q * sig[test]
            info.update(n_cal=len(s), q=q, median_sigma_cal=float(np.median(sig[cal_b])))
        elif m == "aci_dec":
            if gamma is None:
                raise ValueError("ACI needs gamma")
            st = C.abs_scores(yt, bt)
            qrow = np.full(len(yt), np.nan)
            paths = []
            for j in range(k):
                sel = dt == j
                learn = sel & vt  # updates come from the decile's validated test sales
                path = C.aci_monthly(
                    s_b[dec_b == j],
                    st[learn],
                    mt[learn],
                    alpha,
                    gamma,
                    clip=tuple(aci_cfg["alpha_clip"]),
                    lag=int(aci_cfg["reporting_lag_months"]),
                )
                qrow[sel] = path.q[mt[sel] - 1]  # the same path applies to flagged sales
                paths.append(
                    {
                        "decile": j + 1,
                        "alpha": path.alpha.tolist(),
                        "q": path.q.tolist(),
                        "n_validated": path.n.tolist(),
                    }
                )
            lo, hi = bt - qrow, bt + qrow
            info.update(gamma=gamma, paths=paths)
        else:
            raise ValueError(m)
        out[f"{m}_lo"], out[f"{m}_hi"] = lo, hi
        meta["methods"][m] = info
    return out, meta


# --------------------------------------------------------------------------- evaluate


def method_rows(frame: pd.DataFrame, m: str, alpha: float) -> dict[str, np.ndarray]:
    return M.interval_rows(
        frame["y"].to_numpy(),
        frame[f"{m}_lo"].to_numpy(),
        frame[f"{m}_hi"].to_numpy(),
        frame[center_column(m)].to_numpy(),
        alpha,
    )


def score_sample(frame: pd.DataFrame, m: str, alpha: float, k: int, mask: np.ndarray) -> dict:
    rows = method_rows(frame, m, alpha)
    return {
        **M.summarize(rows, mask),
        "by_decile": M.by_group(rows, frame["decile"].to_numpy(), list(range(1, k + 1)), mask),
    }


def tune_candidate(frame: pd.DataFrame, m: str, alpha: float, k: int, min_n: int) -> dict:
    s = score_sample(frame, m, alpha, k, frame["validated"].to_numpy())
    worst = M.worst_group(s["by_decile"], min_n)
    return {
        "worst_decile_coverage": worst["coverage"],
        "worst_decile": worst["group"],
        "median_rel_width": s["median_rel_width"],
        "coverage": s["coverage"],
        "n": s["n"],
        "coverage_by_decile": [g["coverage"] for g in s["by_decile"]],
    }


def choose(cands: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """The registered rule (PREREGISTRATION.md 2.2)."""
    ok = [c for c in cands if c["worst_decile_coverage"] >= threshold]
    if ok:
        return min(ok, key=lambda c: (c["median_rel_width"], -c["worst_decile_coverage"]))
    return max(cands, key=lambda c: (c["worst_decile_coverage"], -c["median_rel_width"]))


def coverage_table(
    frames: dict[int, pd.DataFrame], methods: tuple[str, ...], alpha: float, k: int, min_n: int
) -> dict[str, Any]:
    """Per method: each test year and pooled 2021-2025 on validated test sales, by decile."""
    pooled_frame = pd.concat(frames.values(), ignore_index=True)
    table: dict[str, Any] = {}
    for m in methods:
        years = {
            str(t): score_sample(f, m, alpha, k, f["validated"].to_numpy())
            for t, f in frames.items()
        }
        pooled = score_sample(pooled_frame, m, alpha, k, pooled_frame["validated"].to_numpy())
        cells = [
            {"year": int(t), **g}
            for t, s in years.items()
            for g in s["by_decile"]
            if g.get("n", 0) >= min_n
        ]
        worst = min(cells, key=lambda g: g["coverage"])
        table[m] = {
            "label": LABELS[m],
            "pooled": pooled,
            "by_year": years,
            "worst_decile_year": {
                kk: worst[kk] for kk in ("year", "group", "n", "coverage", "below", "above")
            },
        }
        if m in CQR_METHODS:
            table[m]["pooled_median_quantile_spread_by_decile"] = quantile_spread_by_decile(
                (pooled_frame["cqr_qhi"] - pooled_frame["cqr_qlo"]).to_numpy(),
                pooled_frame["decile"].to_numpy() - 1,
                pooled_frame["validated"].to_numpy(),
                k,
            )
    base = table.get("scp_a")
    for rec in table.values():
        pooled = rec["pooled"]
        bottom, top = pooled["by_decile"][0], pooled["by_decile"][-1]
        summary = {
            "overall": pooled["coverage"],
            "bottom_decile": bottom["coverage"],
            "top_decile": top["coverage"],
            "gap_top_minus_bottom": top["coverage"] - bottom["coverage"],
            "worst_decile_year": rec["worst_decile_year"]["coverage"],
            "yearly_overall": {t: s["coverage"] for t, s in rec["by_year"].items()},
            "yearly_bottom_decile": {
                t: s["by_decile"][0]["coverage"] for t, s in rec["by_year"].items()
            },
            "median_rel_width": pooled["median_rel_width"],
            "bottom_decile_median_rel_width": bottom["median_rel_width"],
            "bottom_decile_median_log_width": bottom["median_log_width"],
        }
        if "pooled_median_quantile_spread_by_decile" in rec:
            summary["bottom_decile_median_quantile_spread"] = rec[
                "pooled_median_quantile_spread_by_decile"
            ][0]
        if base is not None:
            summary["rel_width_vs_scp_a"] = (
                pooled["median_rel_width"] / base["pooled"]["median_rel_width"]
            )
            summary["bottom_decile_rel_width_vs_scp_a"] = (
                bottom["median_rel_width"] / base["pooled"]["by_decile"][0]["median_rel_width"]
            )
        rec["summary"] = summary
    return table


# ------------------------------------------------------------------------------- io


def rounded(obj: Any, digits: int = 6) -> Any:
    if isinstance(obj, float | np.floating):
        v = float(obj)
        return round(v, digits) if np.isfinite(v) else str(v)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [rounded(v, digits) for v in obj]
    return obj


def write_json(name: str, obj: dict[str, Any]) -> None:
    (RESULTS_DIR / name).write_text(json.dumps(rounded(obj), indent=1) + "\n")
    log(f"wrote results/{name}")


def update_runtime(stage: str, value: dict[str, Any]) -> None:
    path = RESULTS_DIR / "runtime.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur[stage] = value
    path.write_text(json.dumps(cur, indent=1) + "\n")


def write_frozen_conformal(gamma: float, rho: float) -> None:
    """Set the conformal block of configs/frozen.yaml; keep its header and point-model block."""
    text = P.FROZEN_PATH.read_text()
    header = "".join(line for line in text.splitlines(keepends=True) if line.startswith("#"))
    frozen = P.load_frozen()
    frozen["conformal"] = {"aci_gamma": float(gamma), "tcp_rho": float(rho)}
    P.FROZEN_PATH.write_text(header + yaml.safe_dump(frozen, sort_keys=False))


def load_predictions(t: int) -> pd.DataFrame:
    path = P.PRED_DIR / f"origin_{t}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `make tune` and `make point` first")
    return pd.read_parquet(path)


# ------------------------------------------------------------------------------- runs


def run_tune(cfg: dict[str, Any]) -> None:
    t = int(cfg["protocol"]["tuning_origin"])
    alpha = float(cfg["alpha"])
    k = int(cfg["groups"]["price_deciles"])
    min_n = int(cfg["groups"]["min_test_sales_for_worst_group"])
    threshold = float(cfg["groups"]["h2_threshold"])
    pr = load_predictions(t)
    if pd.DatetimeIndex(pr["sale_date"]).max() > pd.Timestamp(year=t, month=12, day=31):
        raise AssertionError("the tuning origin must not hold sales after its own year")
    grids = {
        "aci_dec": ("gamma", [float(g) for g in cfg["conformal"]["aci"]["gamma_grid"]]),
        "tcp": ("rho", [float(r) for r in cfg["conformal"]["tcp"]["rho_grid"]]),
    }
    chosen, record = {}, {}
    for m, (param, values) in grids.items():
        cands = []
        for v in values:
            frame, _ = build(pr, t, cfg, (m,), alpha, **{param: v})
            cands.append({param: v, **tune_candidate(frame, m, alpha, k, min_n)})
            log(
                f"{LABELS[m]} {param}={v}: worst decile {cands[-1]['worst_decile_coverage']:.4f}, "
                f"median relative width {cands[-1]['median_rel_width']:.4f}"
            )
        best = choose(cands, threshold)
        chosen[param] = best[param]
        record[m] = {"parameter": param, "candidates": cands, "selected": best[param]}
    write_frozen_conformal(chosen["gamma"], chosen["rho"])
    write_json(
        "tuning_conformal.json",
        {
            "note": (
                "Tuning record for ACI's gamma and TCP's rho on the 2020 tuning origin (never "
                "reported as a result). Calibration rows come from 2017-2019; candidates are "
                "scored on validated 2020 sales, grouped by the reference predicted-price deciles "
                "(arm B's trend-corrected prediction, cut points from arm B's July-December 2019 "
                "calibration predictions). Rule: among candidates whose worst-decile coverage is "
                "at least the threshold, the smallest median relative width; otherwise the highest "
                "worst-decile coverage (ties to the narrower). No 2021-2025 sale is used."
            ),
            "written_by": "scripts/03_intervals.py --tune",
            "origin": int(t),
            "alpha": alpha,
            "threshold": threshold,
            "min_sales_per_decile": min_n,
            "selected": chosen,
            "methods": record,
        },
    )
    log(f"selected gamma={chosen['gamma']}, rho={chosen['rho']}; configs/frozen.yaml updated")


def run_intervals(cfg: dict[str, Any], methods: tuple[str, ...]) -> None:
    frozen = P.load_frozen().get("conformal") or {}
    gamma, rho = frozen.get("aci_gamma"), frozen.get("tcp_rho")
    if gamma is None or rho is None:
        raise SystemExit("ACI gamma and TCP rho are not frozen; run `make tune` first")
    alpha = float(cfg["alpha"])
    k = int(cfg["groups"]["price_deciles"])
    min_n = int(cfg["groups"]["min_test_sales_for_worst_group"])
    INTERVAL_DIR.mkdir(parents=True, exist_ok=True)
    frames, metas = {}, {}
    for t in [int(v) for v in cfg["protocol"]["test_years"]]:
        frame, meta = build(load_predictions(t), t, cfg, methods, alpha, gamma=gamma, rho=rho)
        frame.to_parquet(INTERVAL_DIR / f"origin_{t}.parquet", index=False)
        frames[t], metas[str(t)] = frame, meta
        log(f"origin {t}: {len(frame):,} test sales -> data/intervals/origin_{t}.parquet")
    write_json(
        "intervals.json",
        {
            "note": (
                "What each interval method calibrated, per test year, at alpha = 0.10 in log price: "
                "calibration sizes, conformal quantiles (per reference decile for Mondrian methods), "
                "TCP's effective calibration size and ACI's monthly alpha and quantile per decile "
                "(updated from validated test sales with a one-month reporting lag). For CQR-B and "
                "MCQR-dec, median_quantile_spread_by_decile is the median of q95 - q05 (the "
                "quantile models' own interval before the conformal correction) over validated "
                "test sales, by decile. Deciles are numbered 1 (cheapest) to 10; lists by decile "
                "start with decile 1."
            ),
            "written_by": "scripts/03_intervals.py",
            "frozen": {"aci_gamma": gamma, "tcp_rho": rho},
            "origins": metas,
        },
    )
    table = coverage_table(frames, methods, alpha, k, min_n)
    write_json(
        "coverage_first.json",
        {
            "note": (
                "First coverage table: point estimates without confidence intervals (the paired "
                "block bootstrap and the robustness checks come later, in scripts/04_evaluate.py and "
                "scripts/05_robustness.py). Sample: validated test sales "
                "(algorithmic flag 0) of 2021-2025, by year and pooled (each sale counts once). "
                "Deciles are the reference predicted-price deciles (1 = cheapest). Coverage and "
                "miss shares are fractions; below = sale price under the interval (over-valued). "
                "Relative width = (exp(upper) - exp(lower)) / exp(centre), centre = the method's own "
                "arm's trend-corrected prediction. worst_decile_year is the lowest decile coverage "
                "in any single test year among decile-years with at least min_sales_per_group "
                "sales. For CQR-B and MCQR-dec, pooled_median_quantile_spread_by_decile is the "
                "median of q95 - q05 over the same sales (log points, before the conformal "
                "correction), to compare with median_log_width."
            ),
            "written_by": "scripts/03_intervals.py",
            "alpha": alpha,
            "test_years": [int(t) for t in frames],
            "sample": "validated",
            "min_sales_per_group": min_n,
            "frozen": {"aci_gamma": gamma, "tcp_rho": rho},
            "methods": table,
        },
    )
    print_table(table)


def print_table(table: dict[str, Any]) -> None:
    print(
        f"{'method':9} {'overall':>8} {'bottom':>8} {'top':>8} {'worst dy':>9} "
        f"{'w/SCP-A':>8} {'bot w/A':>8}  yearly bottom"
    )
    for rec in table.values():
        s = rec["summary"]
        yb = " ".join(f"{v:.3f}" for v in s["yearly_bottom_decile"].values())
        print(
            f"{rec['label']:9} {s['overall']:8.4f} {s['bottom_decile']:8.4f} {s['top_decile']:8.4f} "
            f"{s['worst_decile_year']:9.4f} {s.get('rel_width_vs_scp_a', float('nan')):8.3f} "
            f"{s.get('bottom_decile_rel_width_vs_scp_a', float('nan')):8.3f}  {yb}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tune", action="store_true", help="choose ACI gamma and TCP rho on 2020")
    args = ap.parse_args()
    cfg = load_config()
    t0 = time.time()
    if args.tune:
        run_tune(cfg)
        update_runtime("tune_conformal", {"seconds": round(time.time() - t0, 1)})
        return 0
    run_intervals(cfg, MUST + NEXT)
    update_runtime("intervals", {"seconds": round(time.time() - t0, 1)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
