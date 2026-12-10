"""Coverage, widths and interval scores by group, the paired block bootstrap and the
pre-registered readouts H1-H4 (spec sections 4.2-4.3 and 7; PREREGISTRATION.md sections 4-6 and
its amendments).

    uv run python scripts/04_evaluate.py      # `make evaluate`

Reads data/intervals/origin_<t>.parquet (every test sale, validated or flagged, with each method's
bounds), data/predictions/origin_<t>.parquet (arm A's calibration rows, for H1's in-window check)
and the grouping columns of the filtered sample. Writes:

- results/coverage_grid.json: every method x test year (and pooled) x sample (validated, all) x
  grouping (overall, price decile, township, income quintile, class group, repeat-sale status):
  coverage, misses below and above (95% block-bootstrap CIs), mean log width, mean interval score
  and median relative and log widths. Cells with fewer than 30 sales give their count only.
- results/bootstrap_ci.json: the bootstrap's settings and blocks; each method's coverage, miss
  shares, mean log width and mean interval score by decile with CIs, pooled and by year; paired
  differences between every two methods; naive Clopper-Pearson intervals next to the block
  intervals; and 500-replicate block-bootstrap CIs of the median relative widths.
- results/headline.json: H1-H4 with estimates, CIs, the registered rules and the decisions under
  them; the neighbourhood-by-year block sensitivity of every headline CI.
- results/secondary.json: the secondary readouts (township and income-quintile coverage, misses by
  decile, time shift, the 2025 human-review cross-check, income-vintage shares).

Blocks are neighbourhood x sale month within a test year (2,000 replicates, stratified by year for
pooled numbers); the coarse check uses neighbourhood x test year. Fitted models and calibration
quantiles are held fixed. Thresholds and seeds come from configs/default.yaml.
"""

from __future__ import annotations

import json
import time
from itertools import combinations
from typing import Any

from avmcp.config import DATA_DIR, RESULTS_DIR, cap_threads, load_config

cap_threads()

import numpy as np
import pandas as pd

from avmcp import bootstrap as B
from avmcp import data as D
from avmcp import point as P
from avmcp import readouts as R

INTERVAL_DIR = DATA_DIR / "intervals"
PREREGISTRATION = {
    "file": "PREREGISTRATION.md",
    "commit": "e186ad0",
    "settings_commit": "fe0e66a",
    "amendments": [
        {
            "id": 1,
            "date": "2026-12-09",
            "commit": "3bffe11",
            "when": "before any model",
            "what": "clarifications after the Day-1 review (best tier-aware method, H4 readouts for "
            "both groups, test-year facts known at registration, the interval score, the review "
            "cross-check groups, salt-free splits)",
        },
        {
            "id": 2,
            "date": "2026-12-09",
            "commit": "1df7281",
            "corrections": ["71cef2f", "3d99da1"],
            "when": "after the point models and the first coverage table, before any R3 interval "
            "or coverage",
            "what": "R3 is read as a comparison of two feature sets, not of a weak and a strong "
            "model; no retuning",
        },
    ],
}
MAIN_GROUPINGS = [
    f"{g}|{s}"
    for s in ("validated", "all")
    for g in ("overall", "decile", "township", "income", "class_group", "repeat")
]
H_GROUPINGS = [
    "decile_a|validated",
    "decile_x_flag|all",
    "decile_x_repeat|validated",
    "decile_x_any|validated",
    "decile_x_memo|validated",
    "decile_x_repeat|all",
    "decile_x_any|all",
    "decile_x_memo|all",
    "decile_x_class|validated",
    "decile_x_class|all",
    "decile_x_final|all",
] + [f"review_{g}|all" for g in D.REVIEW_ANSWER_GROUPS]
HEADLINE_GROUPINGS = [
    "decile|validated",
    "decile|all",
    "decile_a|validated",
    "decile_x_flag|all",
    "decile_x_repeat|validated",
    "decile_x_any|validated",
    "decile_x_memo|validated",
    "decile_x_final|all",
]
GRID_GROUPINGS = ("overall", "decile", "township", "income", "class_group", "repeat")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rounded(obj: Any, digits: int = 6) -> Any:
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, float | np.floating):
        v = float(obj)
        return round(v, digits) if np.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): rounded(v, digits) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list | tuple):
        return [rounded(v, digits) for v in obj]
    return obj


def write_json(name: str, obj: dict[str, Any], digits: int = 6, compact: bool = False) -> None:
    path = RESULTS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = rounded(obj, digits)
    text = json.dumps(data, separators=(",", ":")) if compact else json.dumps(data, indent=1)
    path.write_text(text + "\n")
    log(f"wrote results/{name} ({path.stat().st_size / 1e6:.2f} MB)")


def update_runtime(stage: str, value: dict[str, Any]) -> None:
    """Record a wall-clock time in results/runtime.json (machine-dependent, unlike the rest)."""
    path = RESULTS_DIR / "runtime.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur[stage] = value
    path.write_text(json.dumps(cur, indent=1) + "\n")


def sj(s: B.Stat) -> dict[str, Any]:
    return R.stat_json(s)


# ------------------------------------------------------------------------------- loading


def load_inputs(cfg: dict[str, Any]):
    years = [int(t) for t in cfg["protocol"]["test_years"]]
    intervals = {t: pd.read_parquet(INTERVAL_DIR / f"origin_{t}.parquet") for t in years}
    cols = ["row_id", "sale_date", "validated", "y", "in_cal_a", "in_cal_b", "in_test", "full_a"]
    predictions = {
        t: pd.read_parquet(P.PRED_DIR / f"origin_{t}.parquet", columns=cols) for t in years
    }
    context = R.load_context()
    return years, intervals, predictions, context


def make_boot(
    E: pd.DataFrame, block: str, replicates: int, seed: int, purpose: str
) -> B.BlockBootstrap:
    return B.BlockBootstrap(E["year"].to_numpy(), E[block].to_numpy(), replicates, seed, purpose)


# ------------------------------------------------------------------------------ per method


def decile_stats(sc: R.Scores, sample: str, periods: list[str], k: int) -> dict[str, Any]:
    """Overall, bottom, top, gap and mean interval score with replicates, per period."""
    g = f"decile|{sample}"
    out: dict[str, Any] = {}
    for p in periods:
        bottom = sc.rate(g, p, [0])
        top = sc.rate(g, p, [k - 1])
        out[p] = {
            "overall": sc.rate(g, p),
            "bottom_decile": bottom,
            "top_decile": top,
            "gap_top_minus_bottom": top - bottom,
            "mean_interval_score": sc.rate(g, p, None, "interval_score"),
            "mean_log_width": sc.rate(g, p, None, "log_width"),
            "deciles": [sc.rate(g, p, [i]) for i in range(k)],
            "n_deciles": [sc.n(g, p, [i]) for i in range(k)],
        }
    return out


def grid_for_method(
    E: pd.DataFrame, sc: R.Scores, groupings: list[R.Grouping], periods: list[str]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for g in groupings:
        name, sample = g.name.split("|")
        if name not in GRID_GROUPINGS:
            continue
        med = R.medians_by(E, sc.ind, g)
        cells = {}
        for p in periods:
            cells[p] = [
                {"group": lab, **R.cell_json(sc, g.name, p, i, med.get((p, i)))}
                for i, lab in enumerate(g.names)
            ]
        out.setdefault(sample, {})[name] = cells
    return out


def decile_table_json(
    st: dict[str, Any], sc: R.Scores, sample: str, periods: list[str], k: int
) -> dict[str, Any]:
    g = f"decile|{sample}"
    out: dict[str, Any] = {}
    for p in periods:
        s = st[p]
        rows = []
        for i in range(k):
            row: dict[str, Any] = {"decile": i + 1, "n": s["n_deciles"][i]}
            for key, value in (
                ("coverage", "covered"),
                ("below", "below"),
                ("above", "above"),
                ("mean_log_width", "log_width"),
                ("mean_interval_score", "interval_score"),
            ):
                stat = sc.rate(g, p, [i], value)
                row[key] = stat.point
                row[f"{key}_ci"] = list(B.percentile_ci(stat.reps))
            rows.append(row)
        out[p] = {
            "n": sc.n(g, p),
            **{
                key: sj(s[key])
                for key in (
                    "overall",
                    "bottom_decile",
                    "top_decile",
                    "gap_top_minus_bottom",
                    "mean_interval_score",
                    "mean_log_width",
                )
            },
            "by_decile": rows,
        }
    return out


# ---------------------------------------------------------------------------------- H1


def h1_block(
    sc: R.Scores, sc_coarse: R.Scores | None, years: list[str], k: int, widening: float
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    g = "decile|validated"
    for key, fn in (
        ("overall", lambda s, p: s.rate(g, p)),
        ("bottom_decile", lambda s, p: s.rate(g, p, [0])),
        ("top_decile", lambda s, p: s.rate(g, p, [k - 1])),
        ("gap_top_minus_bottom", lambda s, p: s.rate(g, p, [k - 1]) - s.rate(g, p, [0])),
    ):
        prim = fn(sc, "pooled")
        coarse = fn(sc_coarse, "pooled") if sc_coarse is not None else None
        rec = {
            "estimate": prim.point,
            **R.reported_ci(
                list(B.percentile_ci(prim.reps)),
                list(B.percentile_ci(coarse.reps)) if coarse else None,
                widening,
            ),
            "yearly": {},
        }
        for p in years:
            st = fn(sc, p)
            rec["yearly"][p] = {"estimate": st.point, "ci": list(B.percentile_ci(st.reps))}
        out[key] = rec
    out["n_bottom_decile"] = sc.n(g, "pooled", [0])
    out["n_top_decile"] = sc.n(g, "pooled", [k - 1])
    return out


def decomposition(
    sc: R.Scores,
    sc_coarse: R.Scores,
    win: B.GroupSums,
    win_coarse: B.GroupSums,
    years: list[str],
    alpha: float,
    k: int,
    widening: float,
) -> dict[str, Any]:
    """H1's split of the bottom-decile shortfall (arm A grouping): market movement = in-window -
    next-year coverage; tier heteroscedasticity = (1 - alpha) - in-window coverage."""
    nominal = 1.0 - alpha
    g = "decile_a|validated"

    def parts(
        scores: R.Scores, w: B.GroupSums, p: str, labels: list[int] | None
    ) -> dict[str, B.Stat]:
        nxt = scores.rate(g, p, labels)
        inw = R.in_window_rate(w, p, labels, k)
        return {
            "in_window": inw,
            "next_year": nxt,
            "shortfall": nxt.scale(-1.0, nominal),
            "market_movement": inw - nxt,
            "tier_heteroscedasticity": inw.scale(-1.0, nominal),
        }

    def rec(p: str, labels: list[int] | None, coarse: bool) -> dict[str, Any]:
        prim = parts(sc, win, p, labels)
        crs = parts(sc_coarse, win_coarse, p, labels) if coarse else None
        out = {}
        for key, st in prim.items():
            c = list(B.percentile_ci(crs[key].reps)) if crs else None
            out[key] = {
                "estimate": st.point,
                **R.reported_ci(list(B.percentile_ci(st.reps)), c, widening),
            }
        return out

    return {
        "grouping": "arm A's own trend-corrected prediction, with decile cut points from arm A's "
        "calibration predictions of the same origin (both evaluations)",
        "in_window": "arm A's calibration homes split into PIN-grouped halves; calibrate on one "
        "half, score the other, swap and average; resampled by neighbourhood x sale month blocks "
        "within each origin's window, independently of the test draws",
        "nominal": nominal,
        "bottom_decile_pooled": rec("pooled", [0], True),
        "bottom_decile_by_year": {p: rec(p, [0], False) for p in years},
        "by_decile_pooled": [
            {"decile": i + 1, **{key: v for key, v in rec("pooled", [i], False).items()}}
            for i in range(k)
        ],
        "n_in_window_by_origin": {
            p: int(
                round(
                    win.point[win.period_index(p), 0].sum()
                    + win.point[win.period_index(p), 2].sum()
                )
            )
            for p in years
        },
    }


# ---------------------------------------------------------------------------------- H3


def h3_for(sc: R.Scores, periods: list[str], k: int) -> dict[str, Any]:
    """Change in coverage when the test set adds flagged sales (all, or each flag type alone)."""
    g = "decile_x_flag|all"
    nf = len(R.FLAG_TYPES)

    def labs(deciles: list[int], flags: list[int]) -> list[int]:
        return [d * nf + f for d in deciles for f in flags]

    out: dict[str, Any] = {}
    for p in periods:
        rec = {}
        for scope, dec in (("bottom_decile", [0]), ("overall", list(range(k)))):
            valid = sc.rate(g, p, labs(dec, [0]))
            allf = sc.rate(g, p, labs(dec, list(range(nf))))
            r = {
                "validated": sj(valid),
                "all": sj(allf),
                "change_all": sj(allf - valid),
                "n_validated": sc.n(g, p, labs(dec, [0])),
                "n_all": sc.n(g, p, labs(dec, list(range(nf)))),
                "_change": allf - valid,
            }
            for fi, name in enumerate(R.FLAG_TYPES[1:], start=1):
                plus = sc.rate(g, p, labs(dec, [0, fi]))
                r[f"change_adding_{name}"] = sj(plus - valid)
                r[f"n_{name}"] = sc.n(g, p, labs(dec, [fi]))
            r["below_change_all"] = sj(
                sc.rate(g, p, labs(dec, list(range(nf))), "below")
                - sc.rate(g, p, labs(dec, [0]), "below")
            )
            r["above_change_all"] = sj(
                sc.rate(g, p, labs(dec, list(range(nf))), "above")
                - sc.rate(g, p, labs(dec, [0]), "above")
            )
            rec[scope] = r
        out[p] = rec
    return out


def h3_final_2025(sc: R.Scores, k: int) -> dict[str, Any]:
    """2025 under the final, human-reviewed flag: change from final-validated to all sales, and
    final-validated vs algorithm-validated (R12)."""
    g = "decile_x_final|all"
    combos = 4  # algo valid/final valid, algo valid/final outlier, algo flagged/final valid, both flagged

    def labs(deciles: list[int], codes: list[int]) -> list[int]:
        return [d * combos + c for d in deciles for c in codes]

    out = {}
    for scope, dec in (("bottom_decile", [0]), ("overall", list(range(k)))):
        final_valid = sc.rate(g, "2025", labs(dec, [0, 2]))
        algo_valid = sc.rate(g, "2025", labs(dec, [0, 1]))
        allf = sc.rate(g, "2025", labs(dec, [0, 1, 2, 3]))
        out[scope] = {
            "final_validated": sj(final_valid),
            "algorithm_validated": sj(algo_valid),
            "all": sj(allf),
            "change_all_minus_final_validated": sj(allf - final_valid),
            "final_minus_algorithm_validated": sj(final_valid - algo_valid),
            "n_final_validated": sc.n(g, "2025", labs(dec, [0, 2])),
            "n_algorithm_validated": sc.n(g, "2025", labs(dec, [0, 1])),
            "n_all": sc.n(g, "2025", labs(dec, [0, 1, 2, 3])),
        }
    return out


def flagged_share(sc: R.Scores, periods: list[str], k: int) -> dict[str, Any]:
    g = "decile_x_flag|all"
    nf = len(R.FLAG_TYPES)
    out = {}
    for p in periods:
        rows = []
        for d in range(k):
            n_all = sc.total(g, p, [d * nf + f for f in range(nf)], "n")
            n_flag = sc.total(g, p, [d * nf + f for f in range(1, nf)], "n")
            st = B.ratio(n_flag[0], n_flag[1], n_all[0], n_all[1])
            row = {
                "decile": d + 1,
                "n": int(round(n_all[0])),
                "flagged_share": st.point,
                "ci": list(B.percentile_ci(st.reps)),
            }
            for f in range(1, nf):
                nt = sc.total(g, p, [d * nf + f], "n")
                row[f"share_{R.FLAG_TYPES[f]}"] = nt[0] / n_all[0] if n_all[0] else None
            rows.append(row)
        out[p] = rows
    return out


def true_price_flagged_share(E: pd.DataFrame, k: int) -> dict[str, Any]:
    """Descriptive contrast: flagged share by deciles of the sale price itself (cut points from
    each test year's own sales), which is mechanically U-shaped because flags are price-based."""
    out = {}
    for t, f in E.groupby("year", sort=True):
        cuts = np.quantile(f["y"].to_numpy(), np.arange(1, k) / k)
        dec = np.searchsorted(cuts, f["y"].to_numpy(), side="right")
        flagged = ~f["validated"].to_numpy(dtype=bool)
        out[str(t)] = [float(flagged[dec == d].mean()) for d in range(k)]
    return out


# ---------------------------------------------------------------------------------- H4


def h4_for(sc: R.Scores, sample: str, periods: list[str], k: int) -> dict[str, Any]:
    """Bottom-decile coverage, below and above shares for repeat and other sales (both
    definitions), the primary contrast and the opposite-direction contrast."""
    out: dict[str, Any] = {}
    for definition, g, n_lab in (
        ("validated_sale_in_window", f"decile_x_repeat|{sample}", 2),
        ("any_earlier_filtered_sale", f"decile_x_any|{sample}", 2),
    ):
        rec: dict[str, Any] = {}
        for p in periods:
            other, rep = [0 * n_lab + 0], [0 * n_lab + 1]
            cells = {}
            for name, lab in (("repeat", rep), ("other", other)):
                cells[name] = {
                    "n": sc.n(g, p, lab),
                    "coverage": sj(sc.rate(g, p, lab)),
                    "below": sj(sc.rate(g, p, lab, "below")),
                    "above": sj(sc.rate(g, p, lab, "above")),
                }
            contrast = sc.rate(g, p, rep, "above") - sc.rate(g, p, other, "above")
            opposite = sc.rate(g, p, other, "below") - sc.rate(g, p, other, "above")
            n_dec = sc.n(g, p, [0, 1])
            rec[p] = {
                **cells,
                "repeat_share_of_bottom_decile": cells["repeat"]["n"] / n_dec if n_dec else None,
                "above_contrast_repeat_minus_other": sj(contrast),
                "other_below_minus_above": sj(opposite),
                "_contrast": contrast,
            }
        out[definition] = rec
    return out


def memorization(sc: R.Scores, sample: str, k: int) -> dict[str, Any]:
    g = f"decile_x_memo|{sample}"
    n_m = len(R.MEMO_LABELS)
    out = {}
    for scope, dec in (("bottom_decile", [0]), ("all_deciles", list(range(k)))):
        fit = [d * n_m + 1 for d in dec]
        cal = [d * n_m + 2 for d in dec]
        diff = sc.rate(g, "pooled", fit, "above") - sc.rate(g, "pooled", cal, "above")
        out[scope] = {
            "fitting_portion": {
                "n": sc.n(g, "pooled", fit),
                "above": sj(sc.rate(g, "pooled", fit, "above")),
                "coverage": sj(sc.rate(g, "pooled", fit)),
            },
            "calibration_portion": {
                "n": sc.n(g, "pooled", cal),
                "above": sj(sc.rate(g, "pooled", cal, "above")),
                "coverage": sj(sc.rate(g, "pooled", cal)),
            },
            "above_difference_fitting_minus_calibration": sj(diff),
            "_diff": diff,
        }
    return out


def months_since_previous(E: pd.DataFrame, ind: dict[str, np.ndarray]) -> dict[str, Any]:
    """Months from the home's latest validated training-window sale to the test sale, for repeat
    sales above vs inside SCP-A's interval (validated sales; point estimates)."""
    out = {}
    v = E["validated"].to_numpy(dtype=bool) & (E["repeat"].to_numpy() == 1)
    for scope, sel in (
        ("bottom_decile", E["decile"].to_numpy() == 0),
        ("all_deciles", np.ones(len(E), dtype=bool)),
    ):
        rec = {}
        for name, m in (
            ("above", ind["above"]),
            ("inside", ind["covered"]),
            ("below", ind["below"]),
        ):
            x = E["months_prev"].to_numpy()[v & sel & m]
            rec[name] = {
                "n": int(len(x)),
                **(
                    {
                        "median": float(np.median(x)),
                        "q25": float(np.percentile(x, 25)),
                        "q75": float(np.percentile(x, 75)),
                    }
                    if len(x) >= R.MIN_CELL
                    else {}
                ),
            }
        out[scope] = rec
    return out


# ------------------------------------------------------------------------- median widths


def median_width_cis(
    E: pd.DataFrame, methods: list[str], boot: B.BlockBootstrap, alpha: float
) -> dict[str, Any]:
    """Pooled median relative width (validated sales), overall and in the cheapest decile, with a
    block-bootstrap CI (row weights from whole blocks), and each method's ratio to SCP-A."""
    v = E["validated"].to_numpy(dtype=bool)
    bottom = v & (E["decile"].to_numpy() == 0)
    rel = {m: R.indicators(E, m, alpha)["rel_width"] for m in methods}
    reps = {
        (m, s): np.empty(boot.replicates) for m in methods for s in ("overall", "bottom_decile")
    }
    for start, w in boot.row_weights(chunk=25):
        for m in methods:
            for s, mask in (("overall", v), ("bottom_decile", bottom)):
                reps[(m, s)][start : start + len(w)] = B.weighted_median(rel[m][mask], w[:, mask])
    out: dict[str, Any] = {"replicates": boot.replicates, "methods": {}}
    for m in methods:
        rec = {}
        for s, mask in (("overall", v), ("bottom_decile", bottom)):
            pt = float(np.median(rel[m][mask]))
            rec[s] = {"estimate": pt, "ci": list(B.percentile_ci(reps[(m, s)]))}
            if "scp_a" in methods:
                base = float(np.median(rel["scp_a"][mask]))
                rr = reps[(m, s)] / reps[("scp_a", s)]
                rec[f"{s}_ratio_to_scp_a"] = {
                    "estimate": pt / base,
                    "ci": list(B.percentile_ci(rr)),
                }
        out["methods"][m] = rec
    out["_reps"] = reps
    return out


# ------------------------------------------------------------------------------------ main


def main() -> int:
    t0 = time.time()
    cfg = load_config()
    alpha = float(cfg["alpha"])
    k = int(cfg["groups"]["price_deciles"])
    min_n = int(cfg["groups"]["min_test_sales_for_worst_group"])
    threshold = float(cfg["groups"]["h2_threshold"])
    rules = cfg["decision_rules"]
    widening = float(rules["block_ci_material_widening"])
    seed = int(cfg["seed"])
    reps_primary = int(cfg["bootstrap"]["replicates_primary"])
    reps_rob = int(cfg["bootstrap"]["replicates_robustness"])
    frozen = P.load_frozen()["conformal"]

    years, intervals, predictions, context = load_inputs(cfg)
    E = R.build_eval_frame(intervals, context, cfg, predictions)
    Wf = R.in_window_frame(predictions, context, cfg)
    methods = R.methods_in(E)
    yrs = [str(t) for t in years]
    periods = yrs + ["pooled"]
    log(
        f"evaluation frame: {len(E):,} test sales, {len(methods)} methods; in-window rows {len(Wf):,}"
    )

    boot = make_boot(E, "block_nm", reps_primary, seed, "test/nbhd_month")
    boot_c = make_boot(E, "block_ny", reps_primary, seed, "test/nbhd_year")
    boot_w = B.BlockBootstrap(
        Wf["origin"].to_numpy(),
        Wf["block_nm"].to_numpy(),
        reps_primary,
        seed,
        "in_window/nbhd_month",
    )
    boot_wc = B.BlockBootstrap(
        Wf["origin"].to_numpy(),
        Wf["block_ny"].to_numpy(),
        reps_primary,
        seed,
        "in_window/nbhd_year",
    )
    boot_med = make_boot(E, "block_nm", reps_rob, seed, "test/nbhd_month/medians")
    log("bootstrap draws ready")

    groupings = R.make_groupings(E, MAIN_GROUPINGS + H_GROUPINGS, k)
    head_groupings = R.make_groupings(E, HEADLINE_GROUPINGS, k)

    # sanity: the point estimates reproduce Day 3's first coverage table
    first = json.loads((RESULTS_DIR / "coverage_first.json").read_text())["methods"]

    grid: dict[str, Any] = {}
    dec_stats: dict[str, dict[str, Any]] = {}
    dec_tables: dict[str, Any] = {}
    cp: dict[str, Any] = {}
    h1: dict[str, Any] = {}
    h3: dict[str, Any] = {}
    h3_final: dict[str, Any] = {}
    h4: dict[str, Any] = {}
    memo: dict[str, Any] = {}
    review: dict[str, Any] = {}
    flag_share: dict[str, Any] = {}
    worst: dict[str, Any] = {}
    worst_by_year: dict[str, dict[str, Any]] = {}
    coarse: dict[str, R.Scores] = {}
    decomp: dict[str, Any] = {}
    months_prev: dict[str, Any] = {}
    win = R.in_window_sums(Wf, boot_w, alpha, k)
    win_c = R.in_window_sums(Wf, boot_wc, alpha, k)
    for m in methods:
        sc = R.Scores(E, m, boot, groupings, alpha)
        pooled_cov = sc.rate("decile|validated", "pooled").point
        if abs(pooled_cov - first[m]["summary"]["overall"]) > 1e-6:
            raise AssertionError(
                f"{m}: pooled coverage {pooled_cov} differs from coverage_first.json"
            )
        grid[m] = {"label": R.METHOD_LABELS[m], **grid_for_method(E, sc, groupings, periods)}
        dec_stats[m] = {s: decile_stats(sc, s, periods, k) for s in ("validated", "all")}
        dec_tables[m] = {
            s: decile_table_json(dec_stats[m][s], sc, s, periods, k) for s in ("validated", "all")
        }
        cp[m] = []
        for i in range(k):
            n_i = sc.n("decile|validated", "pooled", [i])
            cov_i = sc.rate("decile|validated", "pooled", [i])
            k_i = int(round(sc.total("decile|validated", "pooled", [i], "covered")[0]))
            lo, hi = B.percentile_ci(cov_i.reps)
            clo, chi = B.clopper_pearson(k_i, n_i)
            cp[m].append(
                {
                    "decile": i + 1,
                    "n": n_i,
                    "coverage": cov_i.point,
                    "block_ci": [lo, hi],
                    "clopper_pearson_ci": [clo, chi],
                    "width_ratio_block_to_clopper_pearson": (hi - lo) / (chi - clo),
                }
            )
        w = R.worst_cell(sc, "decile|validated", yrs, min_n)
        worst[m] = w
        worst_by_year[m] = {p: R.worst_cell(sc, "decile|validated", [p], min_n) for p in yrs}
        h3[m] = h3_for(sc, periods, k)
        h3_final[m] = h3_final_2025(sc, k)
        h4[m] = {s: h4_for(sc, s, periods, k) for s in ("validated", "all")}
        memo[m] = {s: memorization(sc, s, k) for s in ("validated", "all")}
        if m == "scp_a":
            flag_share = flagged_share(sc, periods, k)
            months_prev = months_since_previous(E, sc.ind)
        review[m] = {}
        for gname in D.REVIEW_ANSWER_GROUPS:
            gg = f"review_{gname}|all"
            review[m][gname] = {
                side: R.cell_json(sc, gg, "2025", i) for i, side in enumerate(sc.labels(gg))
            }
        if m in ("scp_a", "cqr_b"):
            h1[m] = h1_block(sc, None, yrs, k, widening)
        if m in ("scp_a", "cqr_b", "mcp_dec", "aci_dec"):
            coarse[m] = R.Scores(E, m, boot_c, head_groupings, alpha)
            if m in ("scp_a", "cqr_b"):
                h1[m] = h1_block(sc, coarse[m], yrs, k, widening)
            if m == "scp_a":
                decomp = decomposition(sc, coarse[m], win, win_c, yrs, alpha, k, widening)
        # keep only what later cross-method steps need
        del sc
        log(f"{m}: scored")

    # ------------------------------------------------------------------ paired differences
    pairs: dict[str, Any] = {}
    for a, b in combinations(methods, 2):
        rec = {}
        for p in periods:
            sa, sb = dec_stats[a]["validated"][p], dec_stats[b]["validated"][p]
            rec[p] = {
                key: sj(sa[key] - sb[key])
                for key in (
                    "overall",
                    "bottom_decile",
                    "top_decile",
                    "gap_top_minus_bottom",
                    "mean_interval_score",
                    "mean_log_width",
                )
            }
        pairs[f"{a}_minus_{b}"] = rec

    medw = median_width_cis(E, methods, boot_med, alpha)
    log("median-width CIs done")

    # ------------------------------------------------------------------------------- H2
    v_mask = E["validated"].to_numpy(dtype=bool)
    rel = {m: R.indicators(E, m, alpha)["rel_width"] for m in methods}
    bottom_mask = v_mask & (E["decile"].to_numpy() == 0)
    widths = {m: float(np.median(rel[m][v_mask])) for m in methods}
    widths_bottom = {m: float(np.median(rel[m][bottom_mask])) for m in methods}
    cands = [{"method": m, "worst": worst[m]["estimate"], "width": widths[m]} for m in methods]
    winner = R.h2_select(cands, threshold)
    per_year_worst = {m: {int(p): worst_by_year[m][p]["estimate"] for p in yrs} for m in methods}
    year_arr = E["year"].to_numpy()
    four_year_width = {
        m: {t: float(np.median(rel[m][v_mask & (year_arr != t)])) for t in years} for m in methods
    }
    loyo = R.h2_loyo(per_year_worst, four_year_width, years, threshold)
    for rec in loyo:
        held = worst_by_year[rec["chosen"]][str(rec["held_out"])]
        rec["held_out_worst_decile"] = {
            kk: held[kk] for kk in ("group", "n", "estimate", "ci_of_minimum")
        }
        rec["held_out_rel_width_vs_scp_a"] = {
            "overall": float(np.median(rel[rec["chosen"]][v_mask & (year_arr == rec["held_out"])]))
            / float(np.median(rel["scp_a"][v_mask & (year_arr == rec["held_out"])])),
            "bottom_decile": float(
                np.median(rel[rec["chosen"]][bottom_mask & (year_arr == rec["held_out"])])
            )
            / float(np.median(rel["scp_a"][bottom_mask & (year_arr == rec["held_out"])])),
        }
    best_tier = winner["method"] if winner else "mcp_dec"

    def worst_diff(a: str, b: str) -> dict[str, Any]:
        d = B.Stat(
            worst[a]["estimate"] - worst[b]["estimate"], worst[a]["_reps"] - worst[b]["_reps"]
        )
        return sj(d)

    fallback = {
        "aci_dec_vs_mcp_dec": {
            "worst_decile_year_points": worst_diff("aci_dec", "mcp_dec"),
            "bottom_decile_points": sj(
                dec_stats["aci_dec"]["validated"]["pooled"]["bottom_decile"]
                - dec_stats["mcp_dec"]["validated"]["pooled"]["bottom_decile"]
            ),
            "overall_points": sj(
                dec_stats["aci_dec"]["validated"]["pooled"]["overall"]
                - dec_stats["mcp_dec"]["validated"]["pooled"]["overall"]
            ),
            "median_rel_width_ratio": {
                "estimate": widths["aci_dec"] / widths["mcp_dec"],
                "ci": list(
                    B.percentile_ci(
                        medw["_reps"][("aci_dec", "overall")]
                        / medw["_reps"][("mcp_dec", "overall")]
                    )
                ),
            },
            "bottom_decile_median_rel_width_ratio": {
                "estimate": widths_bottom["aci_dec"] / widths_bottom["mcp_dec"],
                "ci": list(
                    B.percentile_ci(
                        medw["_reps"][("aci_dec", "bottom_decile")]
                        / medw["_reps"][("mcp_dec", "bottom_decile")]
                    )
                ),
            },
        },
        "tcp_vs_scp_a": {
            "worst_decile_year_points": worst_diff("tcp", "scp_a"),
            "bottom_decile_points": sj(
                dec_stats["tcp"]["validated"]["pooled"]["bottom_decile"]
                - dec_stats["scp_a"]["validated"]["pooled"]["bottom_decile"]
            ),
            "overall_points": sj(
                dec_stats["tcp"]["validated"]["pooled"]["overall"]
                - dec_stats["scp_a"]["validated"]["pooled"]["overall"]
            ),
            "median_rel_width_ratio": {
                "estimate": widths["tcp"] / widths["scp_a"],
                "ci": list(
                    B.percentile_ci(
                        medw["_reps"][("tcp", "overall")] / medw["_reps"][("scp_a", "overall")]
                    )
                ),
            },
        },
    }
    h2 = {
        "rule": "Among H2-eligible methods, the winner has the smallest pooled median relative "
        "width among those whose coverage point estimate is at least 88% in every predicted-price "
        "decile in all five test years (decile-years with at least 300 validated test sales; "
        "ties: higher worst decile-year coverage). Leave-one-year-out: the same rule on the other "
        "four years (if none qualifies there, the highest worst decile-year coverage, ties to the "
        "narrower), scored on the held-out year. If no method qualifies, report every method's "
        "worst decile-year coverage and width.",
        "threshold": threshold,
        "eligible": methods,
        "candidates": [
            {
                "method": m,
                "label": R.METHOD_LABELS[m],
                "worst_decile_year": {
                    kk: worst[m][kk] for kk in ("period", "group", "n", "estimate", "ci_of_minimum")
                },
                "qualifies": worst[m]["estimate"] >= threshold,
                "median_rel_width": widths[m],
                "bottom_decile_median_rel_width": widths_bottom[m],
                "rel_width_vs_scp_a": widths[m] / widths["scp_a"],
                "bottom_decile_rel_width_vs_scp_a": widths_bottom[m] / widths_bottom["scp_a"],
                "pooled_bottom_decile_coverage": dec_stats[m]["validated"]["pooled"][
                    "bottom_decile"
                ].point,
                "pooled_overall_coverage": dec_stats[m]["validated"]["pooled"]["overall"].point,
            }
            for m in methods
        ],
        "winner": winner["method"] if winner else None,
        "decision": "a method qualifies" if winner else "no method qualifies",
        "leave_one_year_out": [
            {kk: v for kk, v in rec.items() if kk != "candidates"}
            | {"candidates_on_other_years": rec["candidates"]}
            for rec in loyo
        ],
        "fallback_framing": {
            "registered": "Static Mondrian fails time-forward: group-calibrated intervals still "
            "under-cover after market shifts; adaptive calibration recovers X points for Y% more "
            "width. If nothing qualifies, H2 reports the frontier honestly.",
            **fallback,
        },
        "best_tier_aware_method": best_tier,
        "best_tier_aware_method_rule": "the H2 winner; MCP-dec if no method qualifies (Amendment 1, item 1)",
    }

    # ------------------------------------------------------------------------------- H1
    h1_dec = R.h1_decision(
        h1["scp_a"]["bottom_decile"]["estimate"],
        h1["scp_a"]["gap_top_minus_bottom"]["ci"],
        float(rules["h1_bottom_decile_material_below"]),
    )
    h1_out = {
        "rule": "H1 is supported if pooled bottom-decile SCP-A coverage is below 88% and the 95% CI "
        "of the top-minus-bottom gap excludes zero.",
        "threshold": float(rules["h1_bottom_decile_material_below"]),
        "scp_a": h1["scp_a"],
        "cqr_b": h1["cqr_b"],
        "decomposition": decomp,
        "decision": h1_dec,
    }

    # ------------------------------------------------------------------------------- H3
    def coarse_ci(m: str, fn) -> list[float]:
        return list(B.percentile_ci(fn(coarse[m]).reps))

    h3_methods = [x for x in ("scp_a", "cqr_b", "mcp_dec") if x in methods]
    if winner and winner["method"] not in h3_methods:
        h3_methods.append(winner["method"])
    nf = len(R.FLAG_TYPES)
    h3_head = {}
    for m in h3_methods:
        rec = {}
        for scope, dec in (("bottom_decile", [0]), ("overall", list(range(k)))):
            ch = h3[m]["pooled"][scope]["_change"]

            def fn(s: R.Scores, dec=dec) -> B.Stat:
                g = "decile_x_flag|all"
                return s.rate(g, "pooled", [d * nf + f for d in dec for f in range(nf)]) - s.rate(
                    g, "pooled", [d * nf for d in dec]
                )

            ci = R.reported_ci(
                list(B.percentile_ci(ch.reps)), coarse_ci(m, fn) if m in coarse else None, widening
            )
            rec[scope] = {
                "validated": h3[m]["pooled"][scope]["validated"],
                "all": h3[m]["pooled"][scope]["all"],
                "change": {"estimate": ch.point, **ci},
                "framing": R.h3_framing(ci["ci"]),
                **{
                    kk: v
                    for kk, v in h3[m]["pooled"][scope].items()
                    if kk.startswith(("change_adding_", "n_"))
                },
                "yearly_change": {p: h3[m][p][scope]["change_all"] for p in yrs},
            }
        rec["2025_final_flag"] = h3_final[m]
        h3_head[m] = rec
    between = {
        f"{a}_minus_{b}": pairs.get(f"{a}_minus_{b}", {}).get("pooled", {}).get("bottom_decile")
        for a, b in (
            ("scp_a", "mcp_dec"),
            ("cqr_b", "mcp_dec"),
            ("mcp_dec", "aci_dec"),
            ("cqr_b", "mcqr_dec"),
            ("scp_a", "scp_b"),
        )
        if f"{a}_minus_{b}" in pairs
    }
    h3_out = {
        "rule": "Report the change in bottom-decile and overall coverage when the test set adds "
        "the sales the algorithmic flag marks (pooled 2021-2025), for SCP-A, CQR-B, MCP-dec and "
        "the H2 winner, next to the coverage differences between methods; if the 95% CI of the "
        "bottom-decile change includes zero, report no detectable effect. Decompose by flag "
        "type: (a) price only, (b) price plus a non-market reason, (c) price plus only "
        "'Non-person sale' or 'Statistical Anomaly'.",
        "methods": h3_head,
        "between_method_bottom_decile_differences_validated": between,
        "flagged_share_by_predicted_decile": flag_share,
        "flagged_share_by_sale_price_decile": {
            "note": "descriptive contrast: deciles of each test year's own sale prices (mechanically U-shaped)",
            "by_year": true_price_flagged_share(E, k),
        },
    }

    # ------------------------------------------------------------------------------- H4
    def h4_head_for(m: str) -> dict[str, Any]:
        rec = h4[m]["validated"]["validated_sale_in_window"]["pooled"]
        prim = rec["_contrast"]
        ci_c = None
        if m in coarse:
            sc_c = coarse[m]
            g = "decile_x_repeat|validated"
            ci_c = list(
                B.percentile_ci(
                    (
                        sc_c.rate(g, "pooled", [1], "above") - sc_c.rate(g, "pooled", [0], "above")
                    ).reps
                )
            )
        ci = R.reported_ci(list(B.percentile_ci(prim.reps)), ci_c, widening)
        return {
            "primary_contrast": {"estimate": prim.point, **ci},
            "replicates": R.h4_decision(ci["ci"]),
            "by_definition": {
                d: {
                    p: {kk: v for kk, v in r.items() if not kk.startswith("_")}
                    for p, r in h4[m]["validated"][d].items()
                }
                for d in h4[m]["validated"]
            },
        }

    mem = memo["scp_a"]["validated"]
    mem_ci_c = None
    if "scp_a" in coarse:
        g = "decile_x_memo|validated"
        mem_ci_c = list(
            B.percentile_ci(
                (
                    coarse["scp_a"].rate(g, "pooled", [1], "above")
                    - coarse["scp_a"].rate(g, "pooled", [2], "above")
                ).reps
            )
        )
    mem_ci = R.reported_ci(
        list(B.percentile_ci(mem["bottom_decile"]["_diff"].reps)), mem_ci_c, widening
    )
    margin = float(rules["h4_equivalence_margin"])
    h4_out = {
        "rule": "In the bottom predicted-price decile (validated sales), H4 replicates if the 95% CI "
        "of the above-interval share of repeat sales (a validated sale of the home in the training "
        "window) minus that of the other sales lies above zero, for SCP-A. Memorization check "
        "(SCP-A): anchoring is supported if the CI of (above share, home in arm A's fitting "
        "portion) minus (home in arm A's calibration portion) lies above zero; the groups look "
        "alike if the CI lies inside +/-5 points; otherwise inconclusive.",
        "disclosure": "The red-team spot check motivated this hypothesis; it was registered for the full pipeline.",
        "scp_a": h4_head_for("scp_a"),
        "cqr_b": h4_head_for("cqr_b"),
        "memorization_check": {
            "bottom_decile": {
                kk: v for kk, v in mem["bottom_decile"].items() if not kk.startswith("_")
            }
            | {"difference": {"estimate": mem["bottom_decile"]["_diff"].point, **mem_ci}},
            "all_deciles": {
                kk: v for kk, v in mem["all_deciles"].items() if not kk.startswith("_")
            },
            "margin": margin,
            "decision": R.memorization_decision(mem_ci["ci"], margin),
        },
        "months_since_previous_sale_scp_a": months_prev,
    }
    if winner and winner["method"] not in ("scp_a", "cqr_b"):
        h4_out[winner["method"]] = h4_head_for(winner["method"])

    n_valid = {p: int(round(sum(dec_stats["scp_a"]["validated"][p]["n_deciles"]))) for p in periods}
    n_all = {p: int(round(sum(dec_stats["scp_a"]["all"][p]["n_deciles"]))) for p in periods}
    common = {
        "written_by": "scripts/04_evaluate.py",
        "alpha": alpha,
        "test_years": years,
        "frozen": {"aci_gamma": frozen["aci_gamma"], "tcp_rho": frozen["tcp_rho"]},
    }
    headline = {
        "note": "Pre-registered readouts H1-H4 (PREREGISTRATION.md section 5 and its amendments). "
        "Sample: validated test sales (algorithmic flag 0) of 2021-2025 unless a readout says "
        "otherwise; pooled = all five test years, each sale once. CIs: 95% percentile intervals "
        "of a paired block bootstrap (neighbourhood x sale month within test year, 2,000 "
        "replicates, stratified by year when pooled); 'ci' is the reported interval, which is the "
        "neighbourhood x test year interval where that one is more than 25% wider. The bootstrap "
        "holds the fitted models and calibration quantiles fixed. Shares are fractions; "
        "differences are in coverage fractions (0.01 = 1 point).",
        **common,
        "preregistration": PREREGISTRATION,
        "n_validated": n_valid,
        "n_all": n_all,
        "bootstrap": {
            "replicates": reps_primary,
            "block": "nbhd_month",
            "coarse_block": "nbhd_year",
            "coarse_rule": f"the coarse CI is reported where it is more than {widening:.0%} wider",
        },
        "H1": h1_out,
        "H2": h2,
        "H3": h3_out,
        "H4": h4_out,
    }
    write_json("headline.json", headline)

    boot_out = {
        "note": "Paired block bootstrap (spec 7.3): blocks are one neighbourhood in one sale month "
        "of a test year, resampled with replacement within each test year; pooled statistics add "
        "the years (stratified). Every method uses the same draws, so differences are paired. "
        "95% percentile intervals. Validated test sales unless 'all'. by_decile lists start with "
        "decile 1 (cheapest). clopper_pearson: naive exact binomial intervals that treat sales as "
        "independent, next to the block intervals. median_rel_width: 500-replicate block bootstrap "
        "with row weights from whole blocks (lower weighted median).",
        **common,
        "settings": {
            "replicates": reps_primary,
            "replicates_median_widths": reps_rob,
            "seed": seed,
            "ci_level": float(cfg["bootstrap"]["ci_level"]),
            "purposes": {
                "primary": "test/nbhd_month",
                "coarse": "test/nbhd_year",
                "in_window": "in_window/nbhd_month",
                "in_window_coarse": "in_window/nbhd_year",
                "medians": "test/nbhd_month/medians",
            },
            "blocks_nbhd_month_by_year": {str(s): boot.n_blocks[s] for s in boot.strata},
            "blocks_nbhd_year_by_year": {str(s): boot_c.n_blocks[s] for s in boot_c.strata},
            "in_window_blocks_by_origin": {str(s): boot_w.n_blocks[s] for s in boot_w.strata},
            "n_validated": n_valid,
            "n_all": n_all,
        },
        "methods": {
            m: {
                "label": R.METHOD_LABELS[m],
                **dec_tables[m],
                "worst_decile_year": {
                    kk: v for kk, v in worst[m].items() if not kk.startswith("_")
                },
            }
            for m in methods
        },
        "paired_differences": pairs,
        "clopper_pearson": cp,
        "median_rel_width": {kk: v for kk, v in medw.items() if not kk.startswith("_")},
    }
    write_json("bootstrap_ci.json", boot_out)

    write_json(
        "coverage_grid.json",
        {
            "note": "Every method x period x sample x grouping. Cells: n, coverage, below and above "
            "shares with 95% block-bootstrap CIs (2,000 replicates), mean log width, mean interval "
            "score, median relative and log widths. Cells with fewer than 30 sales give n only. "
            "Worst-group statistics elsewhere use groups with at least 300 test sales. Groups: "
            "reference predicted-price deciles (1 = cheapest); townships (codes; names in "
            "township_names); tract income quintiles from the ACS 2019 vintage (1 = lowest), cut "
            "points over tracts weighted by each origin's validated training-window sales; class "
            "groups; repeat-sale status (a validated sale of the home in the training window).",
            **common,
            "min_cell": R.MIN_CELL,
            "min_group_for_worst": min_n,
            "township_names": E.attrs["township_names"],
            "methods": grid,
        },
        digits=5,
        compact=True,
    )

    # ----------------------------------------------------------------------------- secondary
    secondary = secondary_readouts(
        E,
        methods,
        boot,
        groupings,
        alpha,
        periods,
        yrs,
        k,
        min_n,
        best_tier,
        dec_stats,
        pairs,
        worst,
        review,
        flag_share,
    )
    secondary.update(common)
    write_json("secondary.json", secondary)
    update_runtime("evaluate", {"seconds": round(time.time() - t0, 1)})
    log(f"done in {time.time() - t0:.0f} s")
    return 0


def secondary_readouts(
    E,
    methods,
    boot,
    groupings,
    alpha,
    periods,
    yrs,
    k,
    min_n,
    best_tier,
    dec_stats,
    pairs,
    worst,
    review,
    flag_share,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "note": "Secondary readouts (descriptive; PREREGISTRATION.md section 5). Validated test "
        "sales unless 'all'. The best tier-aware method is the H2 winner, or MCP-dec if no method "
        "qualifies (Amendment 1). Worst groups use groups with at least 300 test sales in the "
        "sample summarised.",
        "best_tier_aware_method": best_tier,
    }
    comp = [m for m in ("scp_a", best_tier) if m in methods]
    geo: dict[str, Any] = {}
    for gname in ("township", "income"):
        rec = {}
        for m in comp:
            sc = R.Scores(
                E,
                m,
                boot,
                [g for g in groupings if g.name in (f"{gname}|validated", f"{gname}|all")],
                alpha,
            )
            labels = sc.labels(f"{gname}|validated")
            usable = [i for i, lab in enumerate(labels) if lab != "missing"]
            pooled = [
                {"group": labels[i], **R.cell_json(sc, f"{gname}|validated", "pooled", i)}
                for i in range(len(labels))
            ]
            w = R.worst_cell(sc, f"{gname}|validated", ["pooled"], min_n)
            yearly_worst = {p: R.worst_cell(sc, f"{gname}|validated", [p], min_n) for p in yrs}
            # worst-group statistics exclude the 'missing income' group
            if gname == "income":
                cells = [
                    (p, i)
                    for p in ["pooled"]
                    for i in usable
                    if sc.n(f"{gname}|validated", p, [i]) >= min_n
                ]
                pts = [(p, i, sc.rate(f"{gname}|validated", p, [i])) for p, i in cells]
                pp, ii, st = min(pts, key=lambda c: c[2].point)
                w = {
                    "period": pp,
                    "group": labels[ii],
                    "n": sc.n(f"{gname}|validated", pp, [ii]),
                    "estimate": st.point,
                    "ci_of_minimum": list(
                        B.percentile_ci(np.nanmin(np.stack([c[2].reps for c in pts]), axis=0))
                    ),
                }
            rec[m] = {
                "pooled": pooled,
                "worst_pooled": {kk: v for kk, v in (w or {}).items() if not kk.startswith("_")},
                "worst_by_year": {
                    p: {kk: v for kk, v in (yw or {}).items() if not kk.startswith("_")}
                    for p, yw in yearly_worst.items()
                },
                "groups_with_300_pooled": sum(
                    sc.n(f"{gname}|validated", "pooled", [i]) >= min_n for i in usable
                ),
            }
        geo[gname] = rec
    out["township"] = geo["township"]
    out["income_quintile"] = geo["income"]
    out["income_quintile"]["cut_points_by_origin"] = {
        str(t): v for t, v in E.attrs["income_cuts"].items()
    }
    vint = E["income_vintage"]
    out["income_quintile"]["vintage_share_by_year"] = {
        str(t): {
            "acs_2019": float((g["income_vintage"] == 2019).mean()),
            "other_vintage": float(
                ((g["income_vintage"] != 2019) & g["income_vintage"].notna()).mean()
            ),
            "missing": float(g["income_vintage"].isna().mean()),
        }
        for t, g in E.assign(income_vintage=vint).groupby("year")
    }
    out["miss_direction_by_decile_pooled"] = {}
    for m in methods:
        sc = R.Scores(E, m, boot, [g for g in groupings if g.name == "decile|validated"], alpha)
        out["miss_direction_by_decile_pooled"][m] = [
            {
                "decile": i + 1,
                "n": sc.n("decile|validated", "pooled", [i]),
                "below": sj(sc.rate("decile|validated", "pooled", [i], "below")),
                "above": sj(sc.rate("decile|validated", "pooled", [i], "above")),
            }
            for i in range(k)
        ]

    def diff(a: str, b: str, p: str, key: str) -> dict[str, Any]:
        return sj(dec_stats[a]["validated"][p][key] - dec_stats[b]["validated"][p][key])

    out["time_shift"] = {
        "note": "Coverage by test year for every method, and three paired differences (first "
        "method minus second; 0.01 = 1 point): recent (arm B) minus random (arm A) calibration "
        "for split conformal, ACI-dec minus MCP-dec (what monthly adaptation recovers) and TCP "
        "minus SCP-A (what time-decay weighting recovers). The trend correction on vs off is "
        "robustness check R2 (results/robustness/R2.json).",
        "marginal_coverage_by_year": {
            m: {p: sj(dec_stats[m]["validated"][p]["overall"]) for p in periods} for m in methods
        },
        "bottom_decile_coverage_by_year": {
            m: {p: sj(dec_stats[m]["validated"][p]["bottom_decile"]) for p in periods}
            for m in methods
        },
        "scp_b_minus_scp_a": {
            p: {kk: diff("scp_b", "scp_a", p, kk) for kk in ("overall", "bottom_decile")}
            for p in periods
        },
        "aci_dec_minus_mcp_dec": {
            p: {kk: diff("aci_dec", "mcp_dec", p, kk) for kk in ("overall", "bottom_decile")}
            for p in periods
        },
        "tcp_minus_scp_a": {
            p: {kk: diff("tcp", "scp_a", p, kk) for kk in ("overall", "bottom_decile")}
            for p in periods
        },
        "worst_decile_year": {
            m: {kk: v for kk, v in worst[m].items() if not kk.startswith("_")} for m in methods
        },
    }
    out["review_2025"] = {
        "note": "Hand-reviewed 2025 test sales grouped by the analyst's answers (Amendment 1, item "
        "5); the groups overlap. 'algorithm kept' = validated sample, 'algorithm flagged' = "
        "flagged by the algorithmic flag. Descriptive: the review sample is not random.",
        "methods": review,
    }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
