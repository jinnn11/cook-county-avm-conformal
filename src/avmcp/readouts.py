"""Evaluation frame, groups and the pre-registered readouts (spec 4.2-4.3, 7.1-7.3;
PREREGISTRATION.md sections 4-6 and its amendments).

- `build_eval_frame` joins each test sale's intervals (data/intervals) with the groups fixed before
  the test year: the reference price decile, township, tract income quintile (one fixed ACS
  vintage, cut points over tracts weighted by training-window sales), class group, validation flag
  and flag type, the final (human-reviewed) flag, the analyst's review answers, repeat-sale status
  and arm A's side of the home (H4), and the bootstrap blocks.
- `Scores` holds one method's block-bootstrap sums by group; `rate` turns them into coverage,
  miss shares and mean widths with replicates, so CIs and paired differences come from the same
  draws.
- The decision rules (`h1_decision`, `h2_select`, `h2_loyo`, `h3_framing`, `h4_decision`,
  `memorization_decision`, `reported_ci`) are written out exactly as registered.

Row-level data never leaves this module's callers: outputs are group aggregates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from avmcp import bootstrap as B
from avmcp import conformal as C
from avmcp import data as D
from avmcp import groups as G
from avmcp import metrics as M
from avmcp import point as P
from avmcp import splits as S

METHOD_LABELS = {
    "scp_a": "SCP-A",
    "scp_b": "SCP-B",
    "cqr_b": "CQR-B",
    "mcp_dec": "MCP-dec",
    "aci_dec": "ACI-dec",
    "tcp": "TCP",
    "ncp_b": "NCP-B",
    "mcqr_dec": "MCQR-dec",
}
ARM_A_METHODS = ("scp_a", "tcp")
VALUES = ("n", "covered", "below", "above", "log_width", "interval_score")
FLAG_TYPES = D.FLAG_TYPES  # valid, a_price_only, b_price_nonmarket, c_price_supplementary
MIN_CELL = 30  # cells with fewer sales report their count only (no coverage), see decisions.md
COLLAPSED = 1e-9  # an interval narrower than this is a point (floating-point noise in medians)
MONTH_DAYS = 365.25 / 12
CONTEXT_COLUMNS = [
    "meta_nbhd_code",
    "meta_township_code",
    "meta_township_name",
    "meta_class",
    "pin_id",
    "pin_bucket",
    "meta_sale_date",
    "sale_year",
    "sv_algo_outlier",
    "sv_flag_type",
    "sv_is_outlier",
    "loc_census_acs5_tract_geoid",
    "loc_census_acs5_data_year",
    "acs5_median_income_household_past_year",
    "sv_has_review",
    "sv_review_is_arms_length",
    "sv_review_is_flip",
    "sv_review_has_class_change",
    "sv_review_characteristic_change",
]
MULTI_UNIT_CLASSES = ("211", "212")
CLASS_GROUPS = ("single-family and townhome", "small multi-unit (211, 212)")
REPEAT_LABELS = (
    "no validated sale in the training window",
    "validated sale in the training window",
)
ANY_LABELS = ("no earlier filtered sale", "an earlier filtered sale")
MEMO_LABELS = (
    "not a repeat sale",
    "repeat sale, home in arm A's fitting portion",
    "repeat sale, home in arm A's calibration portion",
)
RECENT_LABELS = (
    "earlier sale before July of t-1 (or no repeat sale)",
    "earlier sale in July-December of t-1",
)


def center_column(method: str) -> str:
    return "center_a" if method in ARM_A_METHODS else "center_b"


# ------------------------------------------------------------------------------- context


def load_context() -> pd.DataFrame:
    """The filtered 2026 sample's grouping columns; row_id is the row's position in the file,
    as in data/predictions and data/intervals."""
    df = D.load_sales(2026, columns=CONTEXT_COLUMNS)
    df["row_id"] = np.arange(len(df), dtype=np.int64)
    return df


def tract_income_table(
    tract: pd.Series, data_year: pd.Series, income: pd.Series, vintage: int
) -> pd.DataFrame:
    """Median household income of each ACS tract from one fixed vintage: the rows whose ACS data
    year is `vintage` (the 2019 sales for 2019); for a tract without such rows, the nearest
    available data year (ties go to the earlier year). Index: tract; columns income, vintage."""
    frame = pd.DataFrame(
        {
            "tract": tract.astype("string"),
            "year": pd.to_numeric(data_year, errors="coerce"),
            "income": pd.to_numeric(income, errors="coerce"),
        }
    ).dropna()
    by = frame.groupby(["tract", "year"], sort=True)["income"].median().reset_index()
    by["distance"] = (by["year"] - vintage).abs()
    best = by.sort_values(["tract", "distance", "year"]).groupby("tract", sort=True).head(1)
    return best.set_index("tract")[["income", "year"]].rename(columns={"year": "vintage"})


def weighted_cuts(values: np.ndarray, weights: np.ndarray, n_groups: int) -> np.ndarray:
    """Inner cut points of `values` at shares 1/n, ..., (n-1)/n of the total weight: cut k is the
    smallest value whose cumulative weight share reaches k/n. Values with zero weight are ignored."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    keep = (w > 0) & np.isfinite(v)
    if not keep.any():
        raise ValueError("no positive weight")
    order = np.argsort(v[keep], kind="stable")
    vs, ws = v[keep][order], w[keep][order]
    share = np.cumsum(ws) / ws.sum()
    targets = np.arange(1, n_groups) / n_groups
    idx = np.searchsorted(share, targets - 1e-12, side="left")
    return vs[np.minimum(idx, len(vs) - 1)]


def assign_weighted(values: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Group 0..len(cuts) by the number of cut points strictly below the value (a value equal to
    cut k belongs to group k-1, matching `weighted_cuts`); NaN gets group len(cuts) + 1."""
    v = np.asarray(values, dtype=float)
    out = np.searchsorted(np.asarray(cuts, dtype=float), v, side="left").astype(np.int64)
    out[~np.isfinite(v)] = len(cuts) + 1
    return out


def earlier_sale(pin: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """True when the same home has another filtered sale on an earlier date."""
    frame = pd.DataFrame({"pin": pin, "d": dates})
    first = frame.groupby("pin")["d"].transform("min")
    return (frame["d"] > first).to_numpy()


def window_sales(
    pin: np.ndarray, dates: pd.DatetimeIndex, validated: np.ndarray, start, end
) -> pd.Series:
    """Latest validated sale date per home inside [start, end] (the training window)."""
    inside = validated & np.asarray((dates >= start) & (dates <= end))
    return pd.Series(dates[inside], index=pin[inside]).groupby(level=0).max()


# ---------------------------------------------------------------------------- eval frame


def build_eval_frame(
    intervals: dict[int, pd.DataFrame],
    context: pd.DataFrame,
    cfg: dict[str, Any],
    predictions: dict[int, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """One row per test sale of every test year, with its groups, blocks and interval bounds.

    `predictions` (data/predictions frames) adds arm A's own decile (H1's decomposition).
    """
    k = int(cfg["groups"]["price_deciles"])
    nq = int(cfg["groups"]["income_quintiles"])
    seed, bits = int(cfg["seed"]), int(cfg["splits"]["bucket_bits"])
    share_a = float(cfg["protocol"]["arm_a"]["calibration_pin_share"])
    dates_all = pd.DatetimeIndex(context["meta_sale_date"])
    pin_all = context["pin_id"].to_numpy()
    valid_all = ~context["sv_algo_outlier"].to_numpy(dtype=bool)
    nbhd_codes, nbhd_idx = np.unique(
        context["meta_nbhd_code"].astype("string"), return_inverse=True
    )
    twp_codes = sorted(context["meta_township_code"].astype("string").dropna().unique())
    twp_index = {c: i for i, c in enumerate(twp_codes)}
    tract_all = context["loc_census_acs5_tract_geoid"].astype("string")
    tract_income = tract_income_table(
        tract_all,
        context["loc_census_acs5_data_year"],
        context["acs5_median_income_household_past_year"],
        int(cfg["groups"]["income_acs_vintage"]),
    )
    earlier_all = earlier_sale(pin_all, dates_all)
    review = D.analyst_review_groups(context)
    flag_code = {name: i for i, name in enumerate(FLAG_TYPES)}
    parts = []
    for t, f in sorted(intervals.items()):
        o = P.make_origin(t, cfg)
        rid = f["row_id"].to_numpy(dtype=np.int64)
        ctx = context.iloc[rid]
        d = pd.DatetimeIndex(ctx["meta_sale_date"])
        if not (d == pd.DatetimeIndex(f["sale_date"])).all():
            raise AssertionError(f"{t}: intervals and the sample disagree on sale dates")
        if not (~ctx["sv_algo_outlier"].to_numpy(dtype=bool) == f["validated"].to_numpy()).all():
            raise AssertionError(f"{t}: intervals and the sample disagree on the flag")
        if (d.year != t).any():
            raise AssertionError(f"{t}: a test sale outside the test year")
        # income quintile: cut points over tracts, weighted by validated training-window sales
        win = valid_all & np.asarray((dates_all >= o.window_start) & (dates_all <= o.window_end))
        weights = tract_all[win].value_counts()
        tw = tract_income.join(weights.rename("w"), how="inner")
        cuts = weighted_cuts(tw["income"].to_numpy(), tw["w"].to_numpy(), nq)
        inc = tract_income["income"].reindex(ctx["loc_census_acs5_tract_geoid"].astype("string"))
        vint = tract_income["vintage"].reindex(ctx["loc_census_acs5_tract_geoid"].astype("string"))
        # repeat sales (H4): a validated sale of the same home in the training window
        last = window_sales(pin_all, dates_all, valid_all, o.window_start, o.window_end)
        pins = ctx["pin_id"].to_numpy()
        last_t = pd.DatetimeIndex(last.reindex(pins).to_numpy())
        repeat = ~pd.isna(last_t)
        months_prev = np.where(repeat, (d - last_t).days / MONTH_DAYS, np.nan)
        cal_side = S.in_split(
            ctx["pin_bucket"], share_a, seed, P.split_purpose("arm_a_calibration", o), bits
        )
        memo = np.where(~repeat, 0, np.where(cal_side, 2, 1))
        # post-hoc (fix3): was the home's latest validated window sale in the window's last six
        # months (July-December of t-1)?
        recent = repeat & np.asarray(last_t >= pd.Timestamp(year=t - 1, month=7, day=1))
        month = d.month.to_numpy()
        cls = ctx["meta_class"].astype("string").isin(MULTI_UNIT_CLASSES).to_numpy(dtype=bool)
        out = pd.DataFrame(
            {
                "year": t,
                "month": month,
                "y": f["y"].to_numpy(),
                "validated": f["validated"].to_numpy(dtype=bool),
                "final_valid": ~ctx["sv_is_outlier"]
                .astype("boolean")
                .fillna(False)
                .to_numpy(dtype=bool),
                "flag": ctx["sv_flag_type"].astype(str).map(flag_code).to_numpy(dtype=np.int64),
                "decile": f["decile"].to_numpy(dtype=np.int64) - 1,
                "township": ctx["meta_township_code"]
                .astype("string")
                .map(twp_index)
                .to_numpy(dtype=np.int64),
                "income": assign_weighted(inc.to_numpy(dtype=float), cuts),
                "income_vintage": vint.to_numpy(dtype=float),
                "class_group": cls.astype(np.int64),
                "repeat": repeat.astype(np.int64),
                "repeat_any": earlier_all[rid].astype(np.int64),
                "memo": memo.astype(np.int64),
                "memo_recent": (2 * memo + recent).astype(np.int64),
                "months_prev": months_prev,
                "nbhd": nbhd_idx[rid],
                "has_review": ctx["sv_has_review"].to_numpy(dtype=bool),
                "price": np.exp(f["y"].to_numpy()),
                "center_a": f["center_a"].to_numpy(),
                "center_b": f["center_b"].to_numpy(),
            }
        )
        for col in D.REVIEW_ANSWER_GROUPS:
            out[f"review_{col}"] = review[col].to_numpy()[rid]
        for col in f.columns:
            if col.endswith(("_lo", "_hi")):
                out[col] = f[col].to_numpy()
        if predictions is not None:
            pr = predictions[t]
            cuts_a = G.decile_cuts(pr.loc[pr["in_cal_a"], "full_a"].to_numpy(dtype=float), k)
            out["decile_a"] = G.assign(out["center_a"].to_numpy(), cuts_a)
        out.attrs["income_cuts"] = cuts.tolist()
        parts.append(out)
    E = pd.concat(parts, ignore_index=True)
    E["block_nm"] = E["nbhd"].to_numpy() * 12 + E["month"].to_numpy() - 1
    E["block_ny"] = E["nbhd"].to_numpy()
    E.attrs["townships"] = twp_codes
    names = (
        context.assign(code=context["meta_township_code"].astype("string"))
        .groupby("code")["meta_township_name"]
        .first()
    )
    E.attrs["township_names"] = [str(names.get(c, "")) for c in twp_codes]
    E.attrs["n_nbhd"] = len(nbhd_codes)
    E.attrs["income_cuts"] = {
        int(t): p.attrs["income_cuts"] for t, p in zip(sorted(intervals), parts, strict=True)
    }
    return E


def methods_in(E: pd.DataFrame) -> list[str]:
    return [m for m in METHOD_LABELS if f"{m}_lo" in E.columns]


def indicators(E: pd.DataFrame, m: str, alpha: float) -> dict[str, np.ndarray]:
    return M.interval_rows(
        E["y"].to_numpy(),
        E[f"{m}_lo"].to_numpy(),
        E[f"{m}_hi"].to_numpy(),
        E[center_column(m)].to_numpy(),
        alpha,
    )


# ----------------------------------------------------------------------------- groupings


@dataclass
class Grouping:
    name: str
    labels: np.ndarray  # (N,) int in [0, len(names)) or -1 (row left out)
    names: list[str]


def _masked(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, np.asarray(values, dtype=np.int64), -1)


def sample_mask(E: pd.DataFrame, sample: str) -> np.ndarray:
    if sample == "validated":
        return E["validated"].to_numpy(dtype=bool)
    if sample == "all":
        return np.ones(len(E), dtype=bool)
    if sample == "final_valid":
        return E["final_valid"].to_numpy(dtype=bool)
    raise ValueError(sample)


def make_groupings(E: pd.DataFrame, names: Sequence[str], k: int = 10) -> list[Grouping]:
    """Named groupings "<grouping>|<sample>"; see the code for the list."""
    out = []
    dec = E["decile"].to_numpy()
    deciles = [str(i + 1) for i in range(k)]
    for full in names:
        g, sample = full.split("|")
        mask = sample_mask(E, sample)
        if g == "overall":
            out.append(Grouping(full, _masked(np.zeros(len(E)), mask), ["all"]))
        elif g == "decile":
            out.append(Grouping(full, _masked(dec, mask), deciles))
        elif g == "decile_a":
            out.append(Grouping(full, _masked(E["decile_a"].to_numpy(), mask), deciles))
        elif g == "township":
            twp = E.attrs["townships"]
            out.append(Grouping(full, _masked(E["township"].to_numpy(), mask), list(twp)))
        elif g == "income":
            n = len(E.attrs["income_cuts"][int(E["year"].iloc[0])]) + 1
            labs = [f"quintile {i + 1}" for i in range(n)] + ["missing"]
            out.append(Grouping(full, _masked(E["income"].to_numpy(), mask), labs))
        elif g == "class_group":
            out.append(
                Grouping(full, _masked(E["class_group"].to_numpy(), mask), list(CLASS_GROUPS))
            )
        elif g == "repeat":
            out.append(Grouping(full, _masked(E["repeat"].to_numpy(), mask), list(REPEAT_LABELS)))
        elif g == "flag":
            out.append(Grouping(full, _masked(E["flag"].to_numpy(), mask), list(FLAG_TYPES)))
        elif g in (
            "decile_x_flag",
            "decile_x_repeat",
            "decile_x_any",
            "decile_x_memo",
            "decile_x_class",
            "decile_x_final",
            "decile_x_memo_recent",
        ):
            col, labs = {
                "decile_x_flag": ("flag", FLAG_TYPES),
                "decile_x_repeat": ("repeat", REPEAT_LABELS),
                "decile_x_any": ("repeat_any", ANY_LABELS),
                "decile_x_memo": ("memo", MEMO_LABELS),
                "decile_x_memo_recent": (
                    "memo_recent",
                    tuple(f"{m} / {r}" for m in MEMO_LABELS for r in RECENT_LABELS),
                ),
                "decile_x_class": ("class_group", CLASS_GROUPS),
                "decile_x_final": (
                    "algo_final",
                    ("valid/valid", "valid/outlier", "flagged/valid", "flagged/outlier"),
                ),
            }[g]
            if col == "algo_final":
                v = 2 * (~E["validated"].to_numpy(dtype=bool)).astype(np.int64) + (
                    ~E["final_valid"].to_numpy(dtype=bool)
                ).astype(np.int64)
            else:
                v = E[col].to_numpy(dtype=np.int64)
            n = len(labs)
            out.append(
                Grouping(
                    full,
                    _masked(dec * n + v, mask),
                    [f"{d}|{lab}" for d in deciles for lab in labs],
                )
            )
        elif g.startswith("review_"):
            # one overlapping analyst-answer group, split by the algorithmic flag
            col = g
            inside = E[col].to_numpy(dtype=bool) & mask
            v = (~E["validated"].to_numpy(dtype=bool)).astype(np.int64)
            out.append(Grouping(full, _masked(v, inside), ["algorithm kept", "algorithm flagged"]))
        else:
            raise ValueError(full)
    return out


# -------------------------------------------------------------------------------- scores


class Scores:
    """One method's bootstrap sums over several groupings (same draws for every method)."""

    def __init__(
        self,
        E: pd.DataFrame,
        m: str,
        boot: B.BlockBootstrap,
        groupings: list[Grouping],
        alpha: float,
    ):
        ind = indicators(E, m, alpha)
        vals = [
            np.ones(len(E)),
            ind["covered"].astype(float),
            ind["below"].astype(float),
            ind["above"].astype(float),
            ind["log_width"],
            ind["interval_score"],
        ]
        self.method = m
        self.ind = ind
        self.groupings = {g.name: g for g in groupings}
        self.offsets: dict[str, int] = {}
        off = 0
        for g in groupings:
            self.offsets[g.name] = off
            off += len(g.names)
        self.sums = boot.sums([(g.labels, len(g.names)) for g in groupings], vals)
        self.periods = boot.periods

    def total(
        self, grouping: str, period: str, labels: Sequence[int] | None, value: str
    ) -> tuple[float, np.ndarray]:
        g = self.groupings[grouping]
        idx = range(len(g.names)) if labels is None else labels
        cols = [self.offsets[grouping] + int(i) for i in idx]
        return self.sums.total(period, VALUES.index(value), cols)

    def rate(
        self,
        grouping: str,
        period: str,
        labels: Sequence[int] | None = None,
        value: str = "covered",
    ) -> B.Stat:
        num = self.total(grouping, period, labels, value)
        den = self.total(grouping, period, labels, "n")
        return B.ratio(num[0], num[1], den[0], den[1])

    def n(self, grouping: str, period: str, labels: Sequence[int] | None = None) -> int:
        return int(round(self.total(grouping, period, labels, "n")[0]))

    def labels(self, grouping: str) -> list[str]:
        return self.groupings[grouping].names


def stat_json(s: B.Stat, level: float = 0.95) -> dict[str, Any]:
    lo, hi = B.percentile_ci(s.reps, level)
    out: dict[str, Any] = {"estimate": s.point, "ci": [lo, hi]}
    und = B.undefined_share(s.reps)
    if und > 0:
        out["undefined_replicates"] = und
    return out


def cell_json(
    sc: Scores, grouping: str, period: str, label: int | list[int], medians: dict | None = None
) -> dict[str, Any]:
    """Coverage, miss shares and mean widths (with CIs) of one cell; counts only below MIN_CELL."""
    labels = label if isinstance(label, list) else [label]
    n = sc.n(grouping, period, labels)
    out: dict[str, Any] = {"n": n}
    if n < MIN_CELL:
        return out
    for key, value in (("coverage", "covered"), ("below", "below"), ("above", "above")):
        st = sc.rate(grouping, period, labels, value)
        lo, hi = B.percentile_ci(st.reps)
        out[key], out[f"{key}_ci"] = st.point, [lo, hi]
    for key, value in (("mean_log_width", "log_width"), ("mean_interval_score", "interval_score")):
        st = sc.rate(grouping, period, labels, value)
        out[key] = st.point
    if medians is not None:
        out.update(medians)
    return out


def medians_by(
    E: pd.DataFrame, ind: dict[str, np.ndarray], g: Grouping
) -> dict[tuple[str, int], dict[str, float]]:
    """Median relative and log widths per (period, label) of a grouping (point estimates)."""
    keep = g.labels >= 0
    frame = pd.DataFrame(
        {
            "year": E["year"].to_numpy()[keep].astype(str),
            "lab": g.labels[keep],
            "rel": ind["rel_width"][keep],
            "logw": ind["log_width"][keep],
        }
    )
    out: dict[tuple[str, int], dict[str, float]] = {}
    for (yr, lab), grp in frame.groupby(["year", "lab"], sort=True):
        out[(str(yr), int(lab))] = {
            "median_rel_width": float(np.median(grp["rel"])),
            "median_log_width": float(np.median(grp["logw"])),
        }
    for lab, grp in frame.groupby("lab", sort=True):
        out[("pooled", int(lab))] = {
            "median_rel_width": float(np.median(grp["rel"])),
            "median_log_width": float(np.median(grp["logw"])),
        }
    return out


# --------------------------------------------------------------------------- worst groups


def worst_cell(
    sc: Scores, grouping: str, periods: Sequence[str], min_n: int, value: str = "covered"
) -> dict[str, Any] | None:
    """The cell with the lowest rate among cells (period x label) with at least `min_n` sales.
    The CI is of the per-replicate minimum over the same eligible cells, so it includes the choice
    of the worst cell; the point estimate is the minimum of the point estimates."""
    cells = []
    for p in periods:
        for i, _ in enumerate(sc.labels(grouping)):
            if sc.n(grouping, p, [i]) >= min_n:
                cells.append((p, i, sc.rate(grouping, p, [i], value)))
    if not cells:
        return None
    p, i, st = min(cells, key=lambda c: c[2].point)
    reps = np.nanmin(np.stack([c[2].reps for c in cells]), axis=0)
    lo, hi = B.percentile_ci(reps)
    return {
        "period": p,
        "group": sc.labels(grouping)[i],
        "n": sc.n(grouping, p, [i]),
        "estimate": st.point,
        "ci_of_minimum": [lo, hi],
        "cells_considered": len(cells),
        "_reps": reps,
    }


# ------------------------------------------------------------------------- decision rules


def reported_ci(
    primary: list[float], coarse: list[float] | None, widening: float
) -> dict[str, Any]:
    """PREREGISTRATION.md 6: where the neighbourhood-by-year CI is more than `widening` wider than
    the primary (neighbourhood-by-month) CI, the wider one is reported and both are shown."""
    out: dict[str, Any] = {"ci_nbhd_month": primary}
    if coarse is None:
        return {**out, "ci": primary, "ci_source": "nbhd_month"}
    wp, wc = primary[1] - primary[0], coarse[1] - coarse[0]
    # a collapsed primary interval (a median that takes few distinct values) counts as a point
    collapsed_ratio = float("inf") if wc > COLLAPSED else 1.0
    ratio = wc / wp if wp > COLLAPSED else collapsed_ratio
    use = coarse if ratio > 1 + widening else primary
    return {
        **out,
        "ci_nbhd_year": coarse,
        "width_ratio_nbhd_year": ratio,
        "ci": use,
        "ci_source": "nbhd_year" if use is coarse else "nbhd_month",
    }


def h1_decision(bottom: float, gap_ci: Sequence[float], threshold: float) -> dict[str, Any]:
    """H1 is supported if pooled bottom-decile SCP-A coverage is below the threshold and the 95% CI
    of the top-minus-bottom gap excludes zero."""
    below = bool(bottom < threshold)
    excludes = bool(gap_ci[0] > 0 or gap_ci[1] < 0)
    return {
        "bottom_decile_below_threshold": below,
        "gap_ci_excludes_zero": excludes,
        "supported": below and excludes,
    }


def h2_select(cands: Sequence[dict[str, Any]], threshold: float) -> dict[str, Any] | None:
    """The registered H2 rule: among candidates whose worst decile-year coverage point estimate
    is at least the threshold, the smallest pooled median relative width (ties: higher worst
    decile-year coverage). None if no candidate qualifies."""
    ok = [c for c in cands if c["worst"] >= threshold]
    if not ok:
        return None
    return min(ok, key=lambda c: (c["width"], -c["worst"]))


def h2_fallback(cands: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The leave-one-year-out fallback when no method qualifies on the four years: the highest
    worst decile-year coverage, ties to the narrower."""
    return max(cands, key=lambda c: (c["worst"], -c["width"]))


def h2_loyo(
    per_year_worst: dict[str, dict[int, float]],
    four_year_width: dict[str, dict[int, float]],
    years: Sequence[int],
    threshold: float,
) -> list[dict[str, Any]]:
    """For each held-out year: apply the H2 rule to the other four years (worst decile-year over
    those years; median relative width pooled over them), falling back to the highest worst
    coverage if none qualifies; return the choice per held-out year."""
    out = []
    for held in years:
        rest = [y for y in years if y != held]
        cands = [
            {
                "method": m,
                "worst": min(per_year_worst[m][y] for y in rest),
                "width": four_year_width[m][held],
            }
            for m in per_year_worst
        ]
        win = h2_select(cands, threshold)
        out.append(
            {
                "held_out": held,
                "chosen": (win or h2_fallback(cands))["method"],
                "qualified_on_other_years": win is not None,
                "candidates": cands,
            }
        )
    return out


def h3_framing(change_ci: Sequence[float]) -> str:
    """If the 95% CI of the bottom-decile change includes zero, report no detectable effect."""
    return "no detectable effect" if change_ci[0] <= 0 <= change_ci[1] else "detectable"


def h4_decision(contrast_ci: Sequence[float]) -> bool:
    """H4 replicates if the 95% CI of (above share of repeat sales - above share of the other
    sales) lies above zero."""
    return bool(contrast_ci[0] > 0)


def memorization_decision(diff_ci: Sequence[float], margin: float) -> str:
    """Anchoring if the CI of (fitting - calibration) above shares lies above zero; 'alike'
    (favouring stale characteristics) if it lies inside +/- margin; otherwise inconclusive."""
    if diff_ci[0] > 0:
        return "anchoring supported"
    if -margin <= diff_ci[0] and diff_ci[1] <= margin:
        return "alike"
    return "inconclusive"


# ------------------------------------------------------------------- H1 decomposition


def in_window_frame(
    predictions: dict[int, pd.DataFrame], context: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Arm A's calibration homes of every origin (inside the window), with arm A's own decile
    (cut points from arm A's calibration predictions), the PIN-grouped halves and blocks."""
    k = int(cfg["groups"]["price_deciles"])
    seed, bits = int(cfg["seed"]), int(cfg["splits"]["bucket_bits"])
    nbhd_codes, nbhd_idx = np.unique(
        context["meta_nbhd_code"].astype("string"), return_inverse=True
    )
    parts = []
    for t, pr in sorted(predictions.items()):
        cal = pr[pr["in_cal_a"]]
        if not cal["validated"].all():
            raise AssertionError("arm A calibration rows must be validated")
        rid = cal["row_id"].to_numpy(dtype=np.int64)
        ctx = context.iloc[rid]
        cuts = G.decile_cuts(cal["full_a"].to_numpy(dtype=float), k)
        d = pd.DatetimeIndex(cal["sale_date"])
        half = S.in_split(ctx["pin_bucket"], 0.5, seed, f"h1_in_window_halves/{t}", bits)
        parts.append(
            pd.DataFrame(
                {
                    "origin": t,
                    "y": cal["y"].to_numpy(),
                    "yhat": cal["full_a"].to_numpy(),
                    "decile_a": G.assign(cal["full_a"].to_numpy(dtype=float), cuts),
                    "half": half,
                    "block_nm": nbhd_idx[rid] * 1000
                    + (d.year.to_numpy() - 2000) * 12
                    + d.month.to_numpy()
                    - 1,
                    "block_ny": nbhd_idx[rid] * 100 + (d.year.to_numpy() - 2000),
                }
            )
        )
    del nbhd_codes
    return pd.concat(parts, ignore_index=True)


def in_window_sums(W: pd.DataFrame, boot: B.BlockBootstrap, alpha: float, k: int) -> B.GroupSums:
    """Per origin: calibrate on one half, score the other, both ways. Values: n and covered for
    direction 1 (score half False with half True's quantile) and direction 2 (the reverse); labels:
    arm A decile."""
    cov1 = np.zeros(len(W))
    cov2 = np.zeros(len(W))
    s = np.abs(W["y"].to_numpy() - W["yhat"].to_numpy())
    half = W["half"].to_numpy(dtype=bool)
    origin = W["origin"].to_numpy()
    for t in np.unique(origin):
        o = origin == t
        q_true = C.conformal_quantile(s[o & half], alpha)
        q_false = C.conformal_quantile(s[o & ~half], alpha)
        cov1[o & ~half] = s[o & ~half] <= q_true
        cov2[o & half] = s[o & half] <= q_false
    vals = [(~half).astype(float), cov1, half.astype(float), cov2]
    return boot.sums([(W["decile_a"].to_numpy(dtype=np.int64), k)], vals)


def in_window_rate(gs: B.GroupSums, period: str, labels: Sequence[int] | None, k: int) -> B.Stat:
    """Average of the two directions' coverage (calibrate on one half, score the other)."""
    cols = list(range(k)) if labels is None else list(labels)
    r = []
    for n_i, c_i in ((0, 1), (2, 3)):
        num = gs.total(period, c_i, cols)
        den = gs.total(period, n_i, cols)
        r.append(B.ratio(num[0], num[1], den[0], den[1]))
    return mean_stat(r[0], r[1])


def mean_stat(a: B.Stat, b: B.Stat) -> B.Stat:
    """The average of two statistics, replicate by replicate."""
    return B.Stat(0.5 * (a.point + b.point), 0.5 * (a.reps + b.reps))
