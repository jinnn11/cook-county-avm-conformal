"""Recompute a few headline numbers from data/intervals and data/interim with plain numpy and
pandas, without avmcp.readouts or scripts/04_evaluate.py, so a shared error in that code would
show up here: SCP-A's pooled coverage of the cheapest and most expensive deciles, one H2 worst
decile-year, H3's cheapest-decile change, H4's primary contrast, the by-year versions of H2's
cells, H3's change and H4's contrast, and a 500-replicate block bootstrap interval written from
scratch. Slow: needs data/ (skips on a fresh clone)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from avmcp.config import DATA_DIR, RESULTS_DIR

pytestmark = pytest.mark.slow
YEARS = (2021, 2022, 2023, 2024, 2025)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    paths = [DATA_DIR / "intervals" / f"origin_{t}.parquet" for t in YEARS]
    sales = DATA_DIR / "interim" / "sales_2026.parquet"
    if not all(p.exists() for p in paths) or not sales.exists():
        pytest.skip("needs data/intervals and data/interim")
    ctx = pd.read_parquet(
        sales, columns=["pin_id", "meta_sale_date", "sv_algo_outlier", "meta_nbhd_code"]
    )
    parts = []
    for t, p in zip(YEARS, paths, strict=True):
        f = pd.read_parquet(p)
        c = ctx.iloc[f["row_id"].to_numpy()]
        # a validated sale of the same home in the training window (Jan t-4 to Dec t-1)
        d = pd.to_datetime(ctx["meta_sale_date"])
        inside = (
            (~ctx["sv_algo_outlier"].astype(bool)) & (d.dt.year >= t - 4) & (d.dt.year <= t - 1)
        )
        homes = set(ctx.loc[inside, "pin_id"])
        parts.append(
            pd.DataFrame(
                {
                    "year": t,
                    "month": pd.to_datetime(f["sale_date"]).dt.month.to_numpy(),
                    "nbhd": c["meta_nbhd_code"].astype(str).to_numpy(),
                    "validated": f["validated"].to_numpy(dtype=bool),
                    "decile": f["decile"].to_numpy(),
                    "repeat": c["pin_id"].isin(homes).to_numpy(),
                    **{
                        f"{m}_{side}": ((f["y"] >= f[f"{m}_lo"]) & (f["y"] <= f[f"{m}_hi"]))
                        if side == "in"
                        else (f["y"] > f[f"{m}_hi"])
                        for m in ("scp_a", "aci_dec")
                        for side in ("in", "above")
                    },
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def headline() -> dict:
    return json.loads((RESULTS_DIR / "headline.json").read_text())


def test_scp_a_end_deciles_and_h3_change(frame: pd.DataFrame, headline: dict) -> None:
    v = frame[frame["validated"]]
    h1 = headline["H1"]["scp_a"]
    assert v.loc[v["decile"] == 1, "scp_a_in"].mean() == pytest.approx(
        h1["bottom_decile"]["estimate"], abs=1e-6
    )
    assert v.loc[v["decile"] == 10, "scp_a_in"].mean() == pytest.approx(
        h1["top_decile"]["estimate"], abs=1e-6
    )
    change = (
        frame.loc[frame["decile"] == 1, "scp_a_in"].mean()
        - v.loc[v["decile"] == 1, "scp_a_in"].mean()
    )
    h3 = headline["H3"]["methods"]["scp_a"]["bottom_decile"]["change"]["estimate"]
    assert change == pytest.approx(h3, abs=1e-6)


def test_aci_dec_worst_decile_year(frame: pd.DataFrame, headline: dict) -> None:
    v = frame[frame["validated"]]
    cells = v.groupby(["year", "decile"])["aci_dec_in"].agg(["mean", "size"])
    cells = cells[cells["size"] >= 300]
    rec = next(c for c in headline["H2"]["candidates"] if c["method"] == "aci_dec")
    worst = rec["worst_decile_year"]
    assert cells["mean"].min() == pytest.approx(worst["estimate"], abs=1e-6)
    year, decile = cells["mean"].idxmin()
    assert (str(year), str(decile)) == (worst["period"], worst["group"])


def test_h4_primary_contrast(frame: pd.DataFrame, headline: dict) -> None:
    b = frame[frame["validated"] & (frame["decile"] == 1)]
    contrast = b.loc[b["repeat"], "scp_a_above"].mean() - b.loc[~b["repeat"], "scp_a_above"].mean()
    h4 = headline["H4"]["scp_a"]["primary_contrast"]["estimate"]
    assert contrast == pytest.approx(h4, abs=1e-6)
    assert (
        int(b["repeat"].sum())
        == (
            headline["H4"]["scp_a"]["by_definition"]["validated_sale_in_window"]["pooled"][
                "repeat"
            ]["n"]
        )
    )


def test_by_year_readouts(frame: pd.DataFrame, headline: dict) -> None:
    """fix4's by-year readouts: ACI-dec's decile-year cells, each year's worst decile and the
    count below the threshold (H2); SCP-A's cheapest-decile change (H3) and primary contrast (H4)
    in each test year."""
    v = frame[frame["validated"]]
    rec = next(c for c in headline["H2"]["candidates"] if c["method"] == "aci_dec")
    cells = v.groupby(["year", "decile"])["aci_dec_in"].agg(["mean", "size"])
    cells = cells[cells["size"] >= 300]
    got = {(c["period"], int(c["decile"])): c for c in rec["decile_years"]}
    assert len(got) == len(cells)
    for (year, decile), row in cells.iterrows():
        c = got[(str(year), int(decile))]
        assert row["mean"] == pytest.approx(c["estimate"], abs=1e-6)
        assert int(row["size"]) == c["n"]
    thr = headline["H2"]["threshold"]
    below = rec["decile_years_below_threshold"]["estimate_below"]
    assert int((cells["mean"] < thr).sum()) == below
    h3 = headline["H3"]["methods"]["scp_a"]["bottom_decile"]["by_year"]
    h4 = headline["H4"]["scp_a"]["by_definition"]["validated_sale_in_window"]
    for y in YEARS:
        worst = rec["worst_decile_by_year"][str(y)]
        assert cells.loc[y, "mean"].min() == pytest.approx(worst["estimate"], abs=1e-6)
        fy, vy = frame[frame["year"] == y], v[v["year"] == y]
        change = (
            fy.loc[fy["decile"] == 1, "scp_a_in"].mean()
            - vy.loc[vy["decile"] == 1, "scp_a_in"].mean()
        )
        assert change == pytest.approx(h3[str(y)]["change"]["estimate"], abs=1e-6)
        b = vy[vy["decile"] == 1]
        contrast = (
            b.loc[b["repeat"], "scp_a_above"].mean() - b.loc[~b["repeat"], "scp_a_above"].mean()
        )
        assert contrast == pytest.approx(
            h4[str(y)]["above_contrast_repeat_minus_other"]["estimate"], abs=1e-6
        )


def test_own_block_bootstrap_matches_the_reported_interval(
    frame: pd.DataFrame, headline: dict
) -> None:
    """Neighbourhood x month blocks resampled within each year, 500 replicates, own code: the
    interval of SCP-A's pooled cheapest-decile coverage matches the 2,000-replicate one within
    Monte Carlo error (0.5 points)."""
    rng = np.random.default_rng(20261209)
    v = frame[frame["validated"]].assign(d1=lambda x: x["decile"] == 1)
    v = v.assign(hit=v["d1"] & v["scp_a_in"])
    reps = 500
    num = np.zeros(reps)
    den = np.zeros(reps)
    for _, g in v.groupby("year"):
        blocks = g.groupby(["nbhd", "month"])[["d1", "hit"]].sum()
        n_b = len(blocks)
        counts = np.stack(
            [np.bincount(rng.integers(0, n_b, n_b), minlength=n_b) for _ in range(reps)]
        )
        num += counts @ blocks["hit"].to_numpy(dtype=float)
        den += counts @ blocks["d1"].to_numpy(dtype=float)
    lo, hi = np.percentile(num / den, [2.5, 97.5])
    ref = headline["H1"]["scp_a"]["bottom_decile"]["ci_nbhd_month"]
    assert lo == pytest.approx(ref[0], abs=0.005)
    assert hi == pytest.approx(ref[1], abs=0.005)
