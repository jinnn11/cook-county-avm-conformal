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
            "what": "clarifications after the re-check of the data step (best tier-aware method, H4 "
            "readouts for "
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
    "decile_x_memo_recent|validated",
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
    "decile_x_memo_recent|validated",
    "township|validated",
    "income|validated",
] + [f"review_{g}|all" for g in D.REVIEW_ANSWER_GROUPS]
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
            cy = fn(sc_coarse, p) if sc_coarse is not None else None
            rec["yearly"][p] = {
                "estimate": st.point,
                **R.reported_ci(
                    list(B.percentile_ci(st.reps)),
                    list(B.percentile_ci(cy.reps)) if cy else None,
                    widening,
                ),
            }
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
        out: dict[str, Any] = {}
        for key, st in prim.items():
            c = list(B.percentile_ci(crs[key].reps)) if crs else None
            out[key] = {
                "estimate": st.point,
                **R.reported_ci(list(B.percentile_ci(st.reps)), c, widening),
            }
        # N of both evaluations (every table names N): test sales in the arm A decile, and
        # in-window calibration sales in it (each scored once, by the other half's quantile)
        cols = list(range(k)) if labels is None else list(labels)
        out["n_next_year"] = sc.n(g, p, labels)
        out["n_in_window"] = int(round(win.total(p, 0, cols)[0] + win.total(p, 2, cols)[0]))
        return out

    return {
        "grouping": "arm A's own trend-corrected prediction, with decile cut points from arm A's "
        "calibration predictions of the same origin (both evaluations)",
        "in_window": "arm A's calibration homes split into PIN-grouped halves; calibrate on one "
        "half, score the other, swap and average; resampled by neighbourhood x sale month blocks "
        "within each origin's window, independently of the test draws",
        "nominal": nominal,
        "bottom_decile_pooled": rec("pooled", [0], True),
        "bottom_decile_by_year": {p: rec(p, [0], True) for p in years},
        "by_decile_pooled": [
            {"decile": i + 1, **{key: v for key, v in rec("pooled", [i], True).items()}}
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


def rate_of(g: str, p: str, labels: list[int] | None, value: str = "covered"):
    """A statistic of Scores: the rate of `value` over some labels of a grouping in one period."""
    return lambda s: s.rate(g, p, labels, value)


def diff_of(g: str, p: str, la: list[int], va: str, lb: list[int], vb: str):
    """A statistic of Scores: rate(la, va) minus rate(lb, vb), on the same draws."""
    return lambda s: s.rate(g, p, la, va) - s.rate(g, p, lb, vb)


def reported(stat, sc: R.Scores, sc_c: R.Scores | None, widening: float) -> dict[str, Any]:
    """`stat(scores)` with its CI. With coarse (neighbourhood x year) scores, the registered
    choice: the coarse CI where it is more than `widening` wider, both shown (PREREGISTRATION.md
    section 6); without, the neighbourhood x month CI."""
    prim = stat(sc)
    if sc_c is None:
        return sj(prim)
    crs = stat(sc_c)
    return {
        "estimate": prim.point,
        **R.reported_ci(
            list(B.percentile_ci(prim.reps)), list(B.percentile_ci(crs.reps)), widening
        ),
    }


def h3_for(
    sc: R.Scores,
    periods: list[str],
    k: int,
    sc_c: R.Scores | None = None,
    widening: float = 0.25,
) -> dict[str, Any]:
    """Change in coverage when the test set adds flagged sales (all, or each flag type alone).
    With coarse scores, every number (pooled and by year) carries the registered CI choice."""
    g = "decile_x_flag|all"
    nf = len(R.FLAG_TYPES)
    every = list(range(nf))

    def labs(deciles: list[int], flags: list[int]) -> list[int]:
        return [d * nf + f for d in deciles for f in flags]

    out: dict[str, Any] = {}
    for p in periods:
        c = sc_c
        rec = {}
        for scope, dec in (("bottom_decile", [0]), ("overall", list(range(k)))):
            v0 = labs(dec, [0])
            r = {
                "validated": reported(rate_of(g, p, v0), sc, c, widening),
                "all": reported(rate_of(g, p, labs(dec, every)), sc, c, widening),
                "change_all": reported(
                    diff_of(g, p, labs(dec, every), "covered", v0, "covered"), sc, c, widening
                ),
                "n_validated": sc.n(g, p, v0),
                "n_all": sc.n(g, p, labs(dec, every)),
            }
            for fi, name in enumerate(R.FLAG_TYPES[1:], start=1):
                r[f"change_adding_{name}"] = reported(
                    diff_of(g, p, labs(dec, [0, fi]), "covered", v0, "covered"), sc, c, widening
                )
                r[f"n_{name}"] = sc.n(g, p, labs(dec, [fi]))
            for side in ("below", "above"):
                r[f"{side}_change_all"] = reported(
                    diff_of(g, p, labs(dec, every), side, v0, side), sc, c, widening
                )
            rec[scope] = r
        out[p] = rec
    return out


def h3_final_2025(
    sc: R.Scores, k: int, sc_c: R.Scores | None = None, widening: float = 0.25
) -> dict[str, Any]:
    """2025 under the final, human-reviewed flag: change from final-validated to all sales, and
    final-validated vs algorithm-validated (R12)."""
    g = "decile_x_final|all"
    combos = 4  # algo valid/final valid, algo valid/final outlier, algo flagged/final valid, both flagged

    def labs(deciles: list[int], codes: list[int]) -> list[int]:
        return [d * combos + c for d in deciles for c in codes]

    out = {}
    for scope, dec in (("bottom_decile", [0]), ("overall", list(range(k)))):
        fv, av, every = labs(dec, [0, 2]), labs(dec, [0, 1]), labs(dec, [0, 1, 2, 3])
        out[scope] = {
            "final_validated": reported(rate_of(g, "2025", fv), sc, sc_c, widening),
            "algorithm_validated": reported(rate_of(g, "2025", av), sc, sc_c, widening),
            "all": reported(rate_of(g, "2025", every), sc, sc_c, widening),
            "change_all_minus_final_validated": reported(
                diff_of(g, "2025", every, "covered", fv, "covered"), sc, sc_c, widening
            ),
            "final_minus_algorithm_validated": reported(
                diff_of(g, "2025", fv, "covered", av, "covered"), sc, sc_c, widening
            ),
            "n_final_validated": sc.n(g, "2025", fv),
            "n_algorithm_validated": sc.n(g, "2025", av),
            "n_all": sc.n(g, "2025", every),
        }
    return out


def flagged_share(
    sc: R.Scores,
    periods: list[str],
    k: int,
    sc_c: R.Scores | None = None,
    widening: float = 0.25,
) -> dict[str, Any]:
    """Share of all test sales in each predicted-price decile that the algorithmic flag marks,
    overall and by flag type."""
    g = "decile_x_flag|all"
    nf = len(R.FLAG_TYPES)

    def share(p: str, d: int, flags: list[int]):
        def stat(s: R.Scores) -> B.Stat:
            n_all = s.total(g, p, [d * nf + f for f in range(nf)], "n")
            n_f = s.total(g, p, [d * nf + f for f in flags], "n")
            return B.ratio(n_f[0], n_f[1], n_all[0], n_all[1])

        return stat

    out = {}
    for p in periods:
        c = sc_c
        rows = []
        for d in range(k):
            row = {
                "decile": d + 1,
                "n": sc.n(g, p, [d * nf + f for f in range(nf)]),
                "flagged": reported(share(p, d, list(range(1, nf))), sc, c, widening),
            }
            for f in range(1, nf):
                row[f"share_{R.FLAG_TYPES[f]}"] = reported(share(p, d, [f]), sc, c, widening)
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


def h4_for(
    sc: R.Scores,
    sample: str,
    periods: list[str],
    k: int,
    sc_c: R.Scores | None = None,
    widening: float = 0.25,
) -> dict[str, Any]:
    """Bottom-decile coverage, below and above shares for repeat and other sales (both
    definitions), the primary contrast and the opposite-direction contrast. With coarse scores,
    every number (pooled and by year) carries the registered CI choice."""
    out: dict[str, Any] = {}
    other, rep = [0], [1]  # decile 1 x (not a repeat sale, repeat sale)
    for definition, g in (
        ("validated_sale_in_window", f"decile_x_repeat|{sample}"),
        ("any_earlier_filtered_sale", f"decile_x_any|{sample}"),
    ):
        rec: dict[str, Any] = {}
        for p in periods:
            c = sc_c
            cells = {}
            for name, lab in (("repeat", rep), ("other", other)):
                cells[name] = {
                    "n": sc.n(g, p, lab),
                    **{
                        key: reported(rate_of(g, p, lab, value), sc, c, widening)
                        for key, value in (
                            ("coverage", "covered"),
                            ("below", "below"),
                            ("above", "above"),
                        )
                    },
                }
            n_dec = sc.n(g, p, other + rep)
            rec[p] = {
                **cells,
                "repeat_share_of_bottom_decile": cells["repeat"]["n"] / n_dec if n_dec else None,
                "above_contrast_repeat_minus_other": reported(
                    diff_of(g, p, rep, "above", other, "above"), sc, c, widening
                ),
                "other_below_minus_above": reported(
                    diff_of(g, p, other, "below", other, "above"), sc, c, widening
                ),
            }
        out[definition] = rec
    return out


def ratio_of_diffs(g: str, p: str, a: list[int], b: list[int], c: list[int], value: str):
    """A statistic of Scores: (rate(a) - rate(b)) / (rate(c) - rate(b)), on the same draws."""

    def stat(s: R.Scores) -> B.Stat:
        ra, rb, rc = (s.rate(g, p, lab, value) for lab in (a, b, c))
        num, den = ra - rb, rc - rb
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = np.where(den.reps != 0, num.reps / np.where(den.reps != 0, den.reps, 1), np.nan)
        return B.Stat(num.point / den.point if den.point else float("nan"), reps)

    return stat


def memorization(
    sc: R.Scores,
    sample: str,
    k: int,
    sc_c: R.Scores | None = None,
    widening: float = 0.25,
    years: list[str] | None = None,
) -> dict[str, Any]:
    """Repeat sales whose home was in arm A's fitting portion vs its calibration portion: above
    shares and coverage, and the difference of the above shares (pooled; with `years`, also each
    test year under `by_year`, as PREREGISTRATION.md section 5 reads every primary readout).
    Post-hoc: the other sales (no validated window sale; the same rows as H4's other
    sales) next to them, so the size of anchoring can be read against the whole repeat-sale
    excess (pooled only)."""
    g = f"decile_x_memo|{sample}"
    n_m = len(R.MEMO_LABELS)
    out = {}

    def registered(p: str, fit: list[int], cal: list[int], oth: list[int]) -> dict[str, Any]:
        portions = {}
        for name, lab in (
            ("fitting_portion", fit),
            ("calibration_portion", cal),
            ("other_sales", oth),
        ):
            portions[name] = {
                "n": sc.n(g, p, lab),
                "above": reported(rate_of(g, p, lab, "above"), sc, sc_c, widening),
                "coverage": reported(rate_of(g, p, lab), sc, sc_c, widening),
            }
        return {
            **portions,
            "above_difference_fitting_minus_calibration": reported(
                diff_of(g, p, fit, "above", cal, "above"), sc, sc_c, widening
            ),
        }

    for scope, dec in (("bottom_decile", [0]), ("all_deciles", list(range(k)))):
        oth = [d * n_m + 0 for d in dec]
        fit = [d * n_m + 1 for d in dec]
        cal = [d * n_m + 2 for d in dec]
        out[scope] = {
            **registered("pooled", fit, cal, oth),
            "post_hoc": {
                "note": "Not registered (post-hoc): the calibration-portion repeat sales, "
                "whose earlier sale the model never saw, against the other sales; and the share of "
                "the fitting-portion repeat sales' excess over the other sales that remains when "
                "the model never saw the earlier sale, (calibration - other) / (fitting - other), "
                "on the same draws.",
                "above_difference_calibration_minus_other": reported(
                    diff_of(g, "pooled", cal, "above", oth, "above"), sc, sc_c, widening
                ),
                "above_difference_fitting_minus_other": reported(
                    diff_of(g, "pooled", fit, "above", oth, "above"), sc, sc_c, widening
                ),
                "unseen_share_of_fitting_excess": reported(
                    ratio_of_diffs(g, "pooled", cal, oth, fit, "above"), sc, sc_c, widening
                ),
            },
        }
        if years:
            out[scope]["by_year"] = {p: registered(p, fit, cal, oth) for p in years}
    return out


def memorization_by_recency(
    sc: R.Scores, sc_c: R.Scores | None = None, widening: float = 0.25
) -> dict[str, Any]:
    """Post-hoc: the memorization check in the cheapest decile split by when the home's
    latest validated window sale happened (July-December of t-1, the window's last six months,
    vs earlier), validated sales, pooled."""
    g = "decile_x_memo_recent|validated"
    n_r = len(R.RECENT_LABELS)
    out: dict[str, Any] = {
        "note": "Not registered (post-hoc). Repeat sales in the cheapest decile, by arm A "
        "portion of the home and by whether its latest validated training-window sale was in "
        "July-December of t-1. Labels: decile 1 x (portion, recency).",
    }

    def lab(portion: int, recent: int) -> list[int]:
        return [portion * n_r + recent]  # decile 1: offset 0

    for name, r in (
        ("earlier_sale_jul_dec_t_minus_1", 1),
        ("earlier_sale_before_jul_t_minus_1", 0),
    ):
        rec: dict[str, Any] = {}
        for portion, pi in (("fitting_portion", 1), ("calibration_portion", 2)):
            rec[portion] = {
                "n": sc.n(g, "pooled", lab(pi, r)),
                "above": reported(rate_of(g, "pooled", lab(pi, r), "above"), sc, sc_c, widening),
            }
        rec["above_difference_fitting_minus_calibration"] = reported(
            diff_of(g, "pooled", lab(1, r), "above", lab(2, r), "above"), sc, sc_c, widening
        )
        out[name] = rec
    for portion, pi in (("fitting_portion", 1), ("calibration_portion", 2)):
        out[f"{portion}_above_recent_minus_older"] = reported(
            diff_of(g, "pooled", lab(pi, 1), "above", lab(pi, 0), "above"), sc, sc_c, widening
        )
    return out


def months_since_previous(
    E: pd.DataFrame,
    ind: dict[str, np.ndarray],
    boot: B.BlockBootstrap,
    boot_c: B.BlockBootstrap,
    widening: float,
    years: list[str] | None = None,
) -> dict[str, Any]:
    """Months from the home's latest validated training-window sale to the test sale, for repeat
    sales above vs inside SCP-A's interval (validated sales): medians with 500-replicate block
    bootstrap CIs (row weights from whole blocks) and the difference above minus inside. `boot_c`
    (neighbourhood x year blocks) gives the registered coarse-block choice. With `years`, the
    same for each test year under `by_year` (every primary readout by year)."""
    v = E["validated"].to_numpy(dtype=bool) & (E["repeat"].to_numpy() == 1)
    months = E["months_prev"].to_numpy()
    year_of = E["year"].astype(str).to_numpy()
    periods = ["pooled", *(years or [])]
    masks = {}
    for scope, sel in (
        ("bottom_decile", E["decile"].to_numpy() == 0),
        ("all_deciles", np.ones(len(E), dtype=bool)),
    ):
        for name in ("above", "inside", "below"):
            key = "covered" if name == "inside" else name
            for p in periods:
                in_p = np.ones(len(E), dtype=bool) if p == "pooled" else year_of == p
                masks[(scope, name, p)] = v & sel & ind[key] & in_p

    def draw(bt: B.BlockBootstrap) -> dict[tuple[str, str], np.ndarray]:
        reps = {k: np.empty(bt.replicates) for k in masks}
        for start, w in bt.row_weights(chunk=50):
            for k, mask in masks.items():
                reps[k][start : start + len(w)] = B.weighted_median(months[mask], w[:, mask])
        return reps

    reps, reps_c = draw(boot), draw(boot_c)

    def ci_pair(r: np.ndarray, rc: np.ndarray) -> dict[str, Any]:
        return R.reported_ci(list(B.percentile_ci(r)), list(B.percentile_ci(rc)), widening)

    def one_period(scope: str, p: str) -> dict[str, Any]:
        rec: dict[str, Any] = {}
        for name in ("above", "inside", "below"):
            key = (scope, name, p)
            x = months[masks[key]]
            rec[name] = {"n": int(len(x))}
            if len(x) >= R.MIN_CELL:
                rec[name]["estimate"] = float(np.median(x))
                rec[name].update(ci_pair(reps[key], reps_c[key]))
                rec[name]["q25"] = float(np.percentile(x, 25))
                rec[name]["q75"] = float(np.percentile(x, 75))
        if "estimate" in rec["above"] and "estimate" in rec["inside"]:
            rec["median_above_minus_inside"] = {
                "estimate": rec["above"]["estimate"] - rec["inside"]["estimate"],
                **ci_pair(
                    reps[(scope, "above", p)] - reps[(scope, "inside", p)],
                    reps_c[(scope, "above", p)] - reps_c[(scope, "inside", p)],
                ),
            }
        return rec

    out: dict[str, Any] = {"replicates": boot.replicates}
    for scope in ("bottom_decile", "all_deciles"):
        out[scope] = one_period(scope, "pooled")
        if years:
            out[scope]["by_year"] = {p: one_period(scope, p) for p in years}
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


# ------------------------------------------------------------- coarse-block sensitivity


def width_ratio(primary: list[float] | tuple[float, float], coarse) -> float:
    """Width of the neighbourhood x year interval over the neighbourhood x month one."""
    wp, wc = primary[1] - primary[0], coarse[1] - coarse[0]
    return wc / wp if wp > 0 else float("nan")


def level_sensitivity(
    sc: R.Scores, sc_c: R.Scores, periods: list[str], k: int, min_n: int
) -> dict[str, list[float]]:
    """How much wider the secondary readouts' levels would be with neighbourhood x year
    blocks. They report neighbourhood x month intervals (the coarse check is registered for
    H1-H4 only), so the ratios are recorded instead: township and income-quintile coverage
    (cells and worst groups with at least `min_n` sales), coverage by test year, miss shares by
    decile (pooled) and the 2025 review cells (at least MIN_CELL sales)."""

    def ratio(g: str, p: str, labels: list[int] | None, value: str = "covered") -> float:
        a = B.percentile_ci(sc.rate(g, p, labels, value).reps)
        b = B.percentile_ci(sc_c.rate(g, p, labels, value).reps)
        return width_ratio(a, b)

    out: dict[str, list[float]] = {
        "township_and_income_cells": [],
        "worst_township": [],
        "coverage_by_year": [],
        "miss_direction_by_decile": [],
        "review_2025": [],
    }
    for g in ("township|validated", "income|validated"):
        for p in periods:
            for i, lab in enumerate(sc.labels(g)):
                if lab != "missing" and sc.n(g, p, [i]) >= min_n:
                    out["township_and_income_cells"].append(ratio(g, p, [i]))
    for p in periods:
        w = R.worst_cell(sc, "township|validated", [p], min_n)
        wc = R.worst_cell(sc_c, "township|validated", [p], min_n)
        if w and wc:
            out["worst_township"].append(width_ratio(w["ci_of_minimum"], wc["ci_of_minimum"]))
        out["coverage_by_year"].append(ratio("decile|validated", p, None))
    for i in range(k):
        for side in ("below", "above"):
            out["miss_direction_by_decile"].append(ratio("decile|validated", "pooled", [i], side))
    for gname in D.REVIEW_ANSWER_GROUPS:
        gg = f"review_{gname}|all"
        for i in range(2):
            if sc.n(gg, "2025", [i]) >= R.MIN_CELL:
                for value in ("covered", "below"):
                    out["review_2025"].append(ratio(gg, "2025", [i], value))
    return out


def summarize_ratios(values: list[float]) -> dict[str, Any]:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if not len(v):
        return {"n": 0}
    return {
        "n": int(len(v)),
        "min": float(v.min()),
        "median": float(np.median(v)),
        "max": float(v.max()),
    }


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
    boot_med_c = make_boot(E, "block_ny", reps_rob, seed, "test/nbhd_year/medians")
    log("bootstrap draws ready")

    groupings = R.make_groupings(E, MAIN_GROUPINGS + H_GROUPINGS, k)
    head_groupings = R.make_groupings(E, HEADLINE_GROUPINGS, k)

    # sanity: the point estimates reproduce the first coverage table (scripts/03_intervals.py)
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
    worst_by_year_c: dict[str, dict[str, Any]] = {}
    decile_years: dict[str, list[dict[str, Any]]] = {}
    coarse_stats: dict[str, dict[str, dict[str, B.Stat]]] = {}
    sens: dict[str, dict[str, list[float]]] = {}
    memo_recent: dict[str, Any] = {}
    worst_c: dict[str, Any] = {}
    cand_cov: dict[str, Any] = {}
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
        sc_c = R.Scores(E, m, boot_c, head_groupings, alpha)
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
            glo, ghi = B.percentile_ci(sc_c.rate("decile|validated", "pooled", [i]).reps)
            clo, chi = B.clopper_pearson(k_i, n_i)
            cp[m].append(
                {
                    "decile": i + 1,
                    "n": n_i,
                    "coverage": cov_i.point,
                    "block_ci": [lo, hi],
                    "coarse_block_ci": [glo, ghi],
                    "clopper_pearson_ci": [clo, chi],
                    "width_ratio_block_to_clopper_pearson": (hi - lo) / (chi - clo),
                    "width_ratio_coarse_block_to_clopper_pearson": (ghi - glo) / (chi - clo),
                }
            )
        w = R.worst_cell(sc, "decile|validated", yrs, min_n)
        worst[m] = w
        worst_by_year[m] = {p: R.worst_cell(sc, "decile|validated", [p], min_n) for p in yrs}
        worst_by_year_c[m] = {p: R.worst_cell(sc_c, "decile|validated", [p], min_n) for p in yrs}
        worst_c[m] = R.worst_cell(sc_c, "decile|validated", yrs, min_n)
        # every decile-year cell H2's rule reads, with the registered CI choice
        decile_years[m] = [
            {
                "period": p,
                "decile": i + 1,
                "n": sc.n("decile|validated", p, [i]),
                **reported(rate_of("decile|validated", p, [i]), sc, sc_c, widening),
            }
            for p in yrs
            for i in range(k)
            if sc.n("decile|validated", p, [i]) >= min_n
        ]
        coarse_stats[m] = {
            p: {
                "overall": sc_c.rate("decile|validated", p),
                "bottom_decile": sc_c.rate("decile|validated", p, [0]),
            }
            for p in periods
        }
        sens[m] = level_sensitivity(sc, sc_c, periods, k, min_n)
        cand_cov[m] = {
            "bottom_decile": reported(
                rate_of("decile|validated", "pooled", [0]), sc, sc_c, widening
            ),
            "overall": reported(rate_of("decile|validated", "pooled", None), sc, sc_c, widening),
        }
        h3[m] = h3_for(sc, periods, k, sc_c, widening)
        h3_final[m] = h3_final_2025(sc, k, sc_c, widening)
        h4[m] = {
            "validated": h4_for(sc, "validated", periods, k, sc_c, widening),
            "all": h4_for(sc, "all", periods, k),
        }
        memo[m] = {
            "validated": memorization(sc, "validated", k, sc_c, widening, years=yrs),
            "all": memorization(sc, "all", k),
        }
        if m == "scp_a":
            flag_share = flagged_share(sc, periods, k, sc_c, widening)
            months_prev = months_since_previous(
                E, sc.ind, boot_med, boot_med_c, widening, years=yrs
            )
            memo_recent = memorization_by_recency(sc, sc_c, widening)
        review[m] = {}
        for gname in D.REVIEW_ANSWER_GROUPS:
            gg = f"review_{gname}|all"
            review[m][gname] = {
                side: R.cell_json(sc, gg, "2025", i) for i, side in enumerate(sc.labels(gg))
            }
        if m in ("scp_a", "cqr_b"):
            h1[m] = h1_block(sc, sc_c, yrs, k, widening)
        if m == "scp_a":
            decomp = decomposition(sc, sc_c, win, win_c, yrs, alpha, k, widening)
        del sc_c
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
    medw_c = median_width_cis(E, methods, boot_med_c, alpha)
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
        held_c = worst_by_year_c[rec["chosen"]][str(rec["held_out"])]
        rec["held_out_worst_decile"] = {
            **{kk: held[kk] for kk in ("group", "n", "estimate")},
            **R.reported_ci(held["ci_of_minimum"], held_c["ci_of_minimum"], widening),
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

    def with_coarse(prim: B.Stat, crs: B.Stat) -> dict[str, Any]:
        return {
            "estimate": prim.point,
            **R.reported_ci(
                list(B.percentile_ci(prim.reps)), list(B.percentile_ci(crs.reps)), widening
            ),
        }

    def worst_diff(a: str, b: str) -> dict[str, Any]:
        d = B.Stat(
            worst[a]["estimate"] - worst[b]["estimate"], worst[a]["_reps"] - worst[b]["_reps"]
        )
        dc = B.Stat(d.point, worst_c[a]["_reps"] - worst_c[b]["_reps"])
        return with_coarse(d, dc)

    def pooled_diff(a: str, b: str, key: str) -> dict[str, Any]:
        prim = dec_stats[a]["validated"]["pooled"][key] - dec_stats[b]["validated"]["pooled"][key]
        crs = coarse_stats[a]["pooled"][key] - coarse_stats[b]["pooled"][key]
        return with_coarse(prim, crs)

    def median_rec(m: str, key: str) -> dict[str, Any]:
        """A median relative width (or its ratio to SCP-A) with the registered CI choice."""
        prim, crs = medw["methods"][m][key], medw_c["methods"][m][key]
        return {"estimate": prim["estimate"], **R.reported_ci(prim["ci"], crs["ci"], widening)}

    def median_ratio(a: str, b: str, scope: str) -> dict[str, Any]:
        est = (widths if scope == "overall" else widths_bottom)[a] / (
            widths if scope == "overall" else widths_bottom
        )[b]
        ci_p = B.percentile_ci(medw["_reps"][(a, scope)] / medw["_reps"][(b, scope)])
        ci_c = B.percentile_ci(medw_c["_reps"][(a, scope)] / medw_c["_reps"][(b, scope)])
        return {"estimate": est, **R.reported_ci(list(ci_p), list(ci_c), widening)}

    fallback = {
        "aci_dec_vs_mcp_dec": {
            "worst_decile_year_points": worst_diff("aci_dec", "mcp_dec"),
            "bottom_decile_points": pooled_diff("aci_dec", "mcp_dec", "bottom_decile"),
            "overall_points": pooled_diff("aci_dec", "mcp_dec", "overall"),
            "median_rel_width_ratio": median_ratio("aci_dec", "mcp_dec", "overall"),
            "bottom_decile_median_rel_width_ratio": median_ratio(
                "aci_dec", "mcp_dec", "bottom_decile"
            ),
        },
        "tcp_vs_scp_a": {
            "worst_decile_year_points": worst_diff("tcp", "scp_a"),
            "bottom_decile_points": pooled_diff("tcp", "scp_a", "bottom_decile"),
            "overall_points": pooled_diff("tcp", "scp_a", "overall"),
            "median_rel_width_ratio": median_ratio("tcp", "scp_a", "overall"),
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
                    **{
                        kk: worst[m][kk]
                        for kk in ("period", "group", "n", "estimate", "cells_considered")
                    },
                    **R.reported_ci(
                        worst[m]["ci_of_minimum"], worst_c[m]["ci_of_minimum"], widening
                    ),
                },
                "qualifies": worst[m]["estimate"] >= threshold,
                "median_rel_width": widths[m],
                "bottom_decile_median_rel_width": widths_bottom[m],
                "rel_width_vs_scp_a": widths[m] / widths["scp_a"],
                "bottom_decile_rel_width_vs_scp_a": widths_bottom[m] / widths_bottom["scp_a"],
                "median_rel_width_interval": median_rec(m, "overall"),
                "width_ratio_to_scp_a": median_rec(m, "overall_ratio_to_scp_a"),
                "bottom_decile_width_ratio_to_scp_a": median_rec(m, "bottom_decile_ratio_to_scp_a"),
                "pooled_bottom_decile_coverage": cand_cov[m]["bottom_decile"],
                "pooled_overall_coverage": cand_cov[m]["overall"],
                "worst_decile_by_year": {
                    p: {
                        **{kk: worst_by_year[m][p][kk] for kk in ("group", "n", "estimate")},
                        **R.reported_ci(
                            worst_by_year[m][p]["ci_of_minimum"],
                            worst_by_year_c[m][p]["ci_of_minimum"],
                            widening,
                        ),
                    }
                    for p in yrs
                },
                "decile_years": decile_years[m],
                "decile_years_below_threshold": {
                    "note": "Descriptive, not registered: how many of the decile-year "
                    "cells that H2's rule reads have a coverage point estimate below the "
                    "threshold, and in how many the reported 95% interval (and the "
                    "neighbourhood x month one) lies wholly below it.",
                    "cells": len(decile_years[m]),
                    "estimate_below": sum(c["estimate"] < threshold for c in decile_years[m]),
                    "reported_ci_wholly_below": sum(
                        c["ci"][1] < threshold for c in decile_years[m]
                    ),
                    "month_block_ci_wholly_below": sum(
                        c["ci_nbhd_month"][1] < threshold for c in decile_years[m]
                    ),
                },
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
    h3_methods = [x for x in ("scp_a", "cqr_b", "mcp_dec") if x in methods]
    if winner and winner["method"] not in h3_methods:
        h3_methods.append(winner["method"])
    h3_head = {}
    for m in h3_methods:
        rec = {}
        for scope in ("bottom_decile", "overall"):
            r = h3[m]["pooled"][scope]
            rec[scope] = {
                "validated": r["validated"],
                "all": r["all"],
                "change": r["change_all"],
                "framing": R.h3_framing(r["change_all"]["ci"]),
                **{
                    kk: v
                    for kk, v in r.items()
                    if kk.startswith(("change_adding_", "n_", "below_", "above_"))
                },
                "yearly_change": {p: h3[m][p][scope]["change_all"] for p in yrs},
                # every part of the readout by year, from the same per-year scores
                "by_year": {
                    p: {
                        "validated": h3[m][p][scope]["validated"],
                        "all": h3[m][p][scope]["all"],
                        "change": h3[m][p][scope]["change_all"],
                        **{
                            kk: v
                            for kk, v in h3[m][p][scope].items()
                            if kk.startswith(("change_adding_", "n_"))
                        },
                    }
                    for p in yrs
                },
            }
        rec["2025_final_flag"] = h3_final[m]
        h3_head[m] = rec
    on_target = [
        m
        for m in methods
        if dec_stats[m]["validated"]["pooled"]["bottom_decile"].point >= threshold
    ]
    pair_list = [("scp_a", "mcp_dec"), ("scp_a", "scp_b"), *combinations(on_target, 2)]
    between = {
        f"{a}_minus_{b}": pooled_diff(a, b, "bottom_decile")
        for a, b in pair_list
        if a in methods and b in methods
    }

    def period_diff(a: str, b: str, key: str, p: str) -> dict[str, Any]:
        prim = dec_stats[a]["validated"][p][key] - dec_stats[b]["validated"][p][key]
        crs = coarse_stats[a][p][key] - coarse_stats[b][p][key]
        return with_coarse(prim, crs)

    between_by_year = {
        f"{a}_minus_{b}": {p: period_diff(a, b, "bottom_decile", p) for p in yrs}
        for a, b in pair_list
        if a in methods and b in methods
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
        "between_method_bottom_decile_differences_validated_by_year": between_by_year,
        "methods_on_target_in_bottom_decile": {
            "rule": "methods whose pooled cheapest-decile coverage of validated sales is at least "
            "the 88% threshold (point estimate); every pair of them is compared above",
            "methods": on_target,
        },
        "flagged_share_by_predicted_decile": flag_share,
        "flagged_share_by_sale_price_decile": {
            "note": "descriptive contrast: deciles of each test year's own sale prices (mechanically U-shaped)",
            "by_year": true_price_flagged_share(E, k),
        },
    }

    # ------------------------------------------------------------------------------- H4
    def h4_head_for(m: str) -> dict[str, Any]:
        v = h4[m]["validated"]
        prim = v["validated_sale_in_window"]["pooled"]["above_contrast_repeat_minus_other"]
        return {
            "primary_contrast": prim,
            "replicates": R.h4_decision(prim["ci"]),
            "by_definition": v,
        }

    mem = memo["scp_a"]["validated"]
    margin = float(rules["h4_equivalence_margin"])
    h4_out = {
        "rule": "In the bottom predicted-price decile (validated sales), H4 replicates if the 95% CI "
        "of the above-interval share of repeat sales (a validated sale of the home in the training "
        "window) minus that of the other sales lies above zero, for SCP-A. Memorization check "
        "(SCP-A): anchoring is supported if the CI of (above share, home in arm A's fitting "
        "portion) minus (home in arm A's calibration portion) lies above zero; the groups look "
        "alike if the CI lies inside +/-5 points; otherwise inconclusive.",
        "disclosure": "A spot check made while the project was planned motivated this hypothesis; "
        "it was registered for the full pipeline.",
        "scp_a": h4_head_for("scp_a"),
        "cqr_b": h4_head_for("cqr_b"),
        "memorization_check": {
            "bottom_decile": mem["bottom_decile"],
            "all_deciles": mem["all_deciles"],
            "margin": margin,
            "decision": R.memorization_decision(
                mem["bottom_decile"]["above_difference_fitting_minus_calibration"]["ci"], margin
            ),
        },
        "months_since_previous_sale_scp_a": months_prev,
        "post_hoc_memorization_by_recency_scp_a": memo_recent,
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
        "note": "Paired block bootstrap (PREREGISTRATION.md section 6): blocks are one neighbourhood in one sale month "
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
    diff_ratios = []
    for a, b in (("scp_b", "scp_a"), ("aci_dec", "mcp_dec"), ("tcp", "scp_a")):
        for p in periods:
            for key in ("overall", "bottom_decile"):
                prim = dec_stats[a]["validated"][p][key] - dec_stats[b]["validated"][p][key]
                crs = coarse_stats[a][p][key] - coarse_stats[b][p][key]
                diff_ratios.append(
                    width_ratio(B.percentile_ci(prim.reps), B.percentile_ci(crs.reps))
                )
    families = list(next(iter(sens.values())))
    secondary["coarse_block_sensitivity"] = {
        "note": "The secondary readouts report neighbourhood x month intervals (the coarse "
        "check is registered for H1-H4 only). These are the ratios of the neighbourhood x test "
        "year interval's width to the reported one, over every method: levels (coverage and miss "
        "shares of the cells in each table, worst townships) and the paired differences of the "
        "time-shift table (pooled and by year). Same 2,000-replicate draws as the headline.",
        "levels": summarize_ratios([x for m in methods for f in families for x in sens[m][f]]),
        "levels_by_family": {
            f: summarize_ratios([x for m in methods for x in sens[m][f]]) for f in families
        },
        "paired_differences": summarize_ratios(diff_ratios),
    }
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
    out["township_names"] = dict(zip(E.attrs["townships"], E.attrs["township_names"], strict=True))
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
                "below_minus_above": sj(
                    sc.rate("decile|validated", "pooled", [i], "below")
                    - sc.rate("decile|validated", "pooled", [i], "above")
                ),
            }
            for i in range(k)
        ]
    # Every decile split by repeat-sale status, for the miss-direction figure (added for the figures;
    # descriptive, not a registered readout: H4 itself reads the cheapest decile only).
    g_rep = "decile_x_repeat|validated"
    n_rep = len(R.REPEAT_LABELS)
    by_rep: dict[str, Any] = {
        "note": "Pooled 2021-2025, validated test sales, every decile split by whether the home "
        "has a validated sale in the origin's training window (H4's grouping). Descriptive, "
        "added for figures/miss_direction; neighbourhood x month blocks. inside = "
        "coverage.",
        "groups": {"other": R.REPEAT_LABELS[0], "repeat": R.REPEAT_LABELS[1]},
        "methods": {},
    }
    for m in comp:
        sc = R.Scores(E, m, boot, [g for g in groupings if g.name == g_rep], alpha)
        labels = sc.labels(g_rep)
        rows = []
        for i in range(k):
            rec: dict[str, Any] = {"decile": i + 1}
            for v, key in enumerate(("other", "repeat")):
                lab = [i * n_rep + v]
                if labels[lab[0]] != f"{i + 1}|{R.REPEAT_LABELS[v]}":
                    raise AssertionError(f"unexpected label order in {g_rep}: {labels[lab[0]]}")
                rec[key] = {
                    "n": sc.n(g_rep, "pooled", lab),
                    "inside": sj(sc.rate(g_rep, "pooled", lab)),
                    "below": sj(sc.rate(g_rep, "pooled", lab, "below")),
                    "above": sj(sc.rate(g_rep, "pooled", lab, "above")),
                }
            rows.append(rec)
        by_rep["methods"][m] = rows
    out["miss_direction_by_decile_and_repeat_pooled"] = by_rep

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
    # the final review label alongside each group (Amendment 1, item 5)
    in_2025 = E["year"].to_numpy() == 2025
    final_valid = E["final_valid"].to_numpy(dtype=bool)
    algo_valid = E["validated"].to_numpy(dtype=bool)
    final_counts: dict[str, Any] = {}
    for gname in D.REVIEW_ANSWER_GROUPS:
        inside = E[f"review_{gname}"].to_numpy(dtype=bool) & in_2025
        final_counts[gname] = {}
        for side, sel in (("algorithm kept", algo_valid), ("algorithm flagged", ~algo_valid)):
            rec = {
                "final_valid": int((inside & sel & final_valid).sum()),
                "final_outlier": int((inside & sel & ~final_valid).sum()),
            }
            if rec["final_valid"] + rec["final_outlier"] != review["scp_a"][gname][side]["n"]:
                raise AssertionError(f"review group {gname}, {side}: counts disagree")
            final_counts[gname][side] = rec
    out["review_2025"] = {
        "note": "Hand-reviewed 2025 test sales grouped by the analyst's answers (Amendment 1, item "
        "5); the groups overlap. 'algorithm kept' = validated sample, 'algorithm flagged' = "
        "flagged by the algorithmic flag. Descriptive: the review sample is not random. "
        "final_label_counts: how many sales of each group the final, human-reviewed label "
        "(sv_is_outlier) calls valid or an outlier, for reference.",
        "methods": review,
        "final_label_counts": final_counts,
    }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
