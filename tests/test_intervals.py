"""scripts/03_intervals.py: the registered selection rule (PREREGISTRATION.md 2.2), which chose
ACI's gamma and TCP's rho on the 2020 origin and which H2 reuses; the tracked record of that choice;
and the wiring of `build()` on a synthetic origin: which calibration set and centre each method
uses, decile cut points from arm B's calibration predictions, quantiles that ignore test-year
prices except through ACI's lagged updates, ACI learning only from validated sales, and robustness
variants that keep the reference deciles."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from avmcp import groups as G
from avmcp import point as P
from avmcp.config import RESULTS_DIR, ROOT

_spec = importlib.util.spec_from_file_location("intervals_script", ROOT / "scripts/03_intervals.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

ALPHA = 0.10
GAMMA = 0.05
T = 2021  # synthetic test year: window 2017-2020, arm B calibrates on July-December 2020
METHODS = S.MUST + S.NEXT
NON_ACI = tuple(m for m in METHODS if m != "aci_dec")
ARM_B_METHODS = tuple(m for m in METHODS if m not in S.ARM_A_METHODS)


# ------------------------------------------------------------------------- selection rule


def cand(v: float, worst: float, width: float) -> dict:
    return {"v": v, "worst_decile_coverage": worst, "median_rel_width": width}


def test_narrowest_qualifying_value_wins() -> None:
    cands = [cand(1, 0.89, 0.70), cand(2, 0.95, 0.90), cand(3, 0.87, 0.50)]
    assert S.choose(cands, 0.88)["v"] == 1  # 3 is narrower but below 88%


def test_ties_in_width_go_to_the_higher_worst_decile() -> None:
    assert S.choose([cand(1, 0.89, 0.7), cand(2, 0.91, 0.7)], 0.88)["v"] == 2


def test_without_a_qualifying_value_the_highest_worst_decile_wins_ties_to_narrower() -> None:
    assert S.choose([cand(1, 0.56, 1.12), cand(2, 0.57, 1.13)], 0.88)["v"] == 2
    assert S.choose([cand(1, 0.57, 1.13), cand(2, 0.57, 1.12)], 0.88)["v"] == 2


def test_tracked_gamma_and_rho_follow_the_registered_rule_on_2020(cfg: dict) -> None:
    """results/tuning_conformal.json used the 2020 origin and exactly the registered grids, its
    selections follow `choose`, and configs/frozen.yaml holds them."""
    path = RESULTS_DIR / "tuning_conformal.json"
    if not path.exists():
        pytest.skip("results/tuning_conformal.json is written by `make tune`")
    rec = json.loads(path.read_text())
    assert rec["origin"] == int(cfg["protocol"]["tuning_origin"]) == 2020
    assert rec["alpha"] == float(cfg["alpha"])
    assert rec["threshold"] == float(cfg["groups"]["h2_threshold"]) == 0.88
    assert rec["min_sales_per_decile"] == int(cfg["groups"]["min_test_sales_for_worst_group"])
    grids = {
        "aci_dec": ("gamma", cfg["conformal"]["aci"]["gamma_grid"]),
        "tcp": ("rho", cfg["conformal"]["tcp"]["rho_grid"]),
    }
    assert set(rec["methods"]) == set(grids)
    for m, (param, grid) in grids.items():
        r = rec["methods"][m]
        assert r["parameter"] == param
        assert [c[param] for c in r["candidates"]] == [float(v) for v in grid]
        assert r["selected"] == S.choose(r["candidates"], rec["threshold"])[param]
        assert rec["selected"][param] == r["selected"]
    frozen = P.load_frozen()["conformal"]
    assert frozen == {"aci_gamma": rec["selected"]["gamma"], "tcp_rho": rec["selected"]["rho"]}


# ------------------------------------------------------------------- build() on a toy origin


def synthetic_origin(seed: int = 0) -> pd.DataFrame:
    """A data/predictions-like frame for test year 2021: arm-A-only calibration homes across
    2017 to June 2020, homes in both calibration sets (July-December 2020), arm-B-only calibration
    homes (July-December 2020) and 2021 test sales, about 12% of them flagged. Cheaper homes are
    noisier, and the test year drifts up."""
    rng = np.random.default_rng(seed)

    def days(start: str, end: str, n: int) -> pd.DatetimeIndex:
        lo, hi = pd.Timestamp(start), pd.Timestamp(end)
        return pd.DatetimeIndex(lo + pd.to_timedelta(rng.integers(0, (hi - lo).days + 1, n), "D"))

    blocks = [  # (n, first day, last day, in_cal_a, in_cal_b, in_test)
        (700, "2017-01-01", "2020-06-30", True, False, False),
        (150, "2020-07-01", "2020-12-31", True, True, False),
        (600, "2020-07-01", "2020-12-31", False, True, False),
        (1500, "2021-01-01", "2021-12-31", False, False, True),
    ]
    parts = []
    for n, lo, hi, a, b, test in blocks:
        ref = 12.3 + rng.normal(0, 0.5, n)
        sd = np.where(ref < 12.0, 0.45, 0.15)
        y = ref + rng.normal(0, 1, n) * sd + (0.05 if test else 0.0)
        frame = pd.DataFrame(
            {
                "sale_date": days(lo, hi, n),
                "validated": (rng.uniform(size=n) > 0.12) if test else np.ones(n, dtype=bool),
                "y": y,
                "in_cal_a": a,
                "in_cal_b": b,
                "in_test": test,
                "full_b": ref,
                "full_a": ref + rng.normal(0, 0.05, n),
                "q05_b": ref - 1.645 * sd * rng.uniform(0.8, 1.2, n),
                "q95_b": ref + 1.645 * sd * rng.uniform(0.8, 1.2, n),
                "sigma_b": sd * rng.uniform(0.8, 1.2, n),
                "basic_a": ref + rng.normal(0, 0.08, n),
                "basic_b": ref + rng.normal(0, 0.08, n),
            }
        )
        # without the trend correction (R2): it is zero inside each arm's fitting window
        frame["full_a_raw"] = frame["full_a"] - (0.03 if test else 0.0)
        for c in ("full_b", "q05_b", "q95_b"):
            frame[f"{c}_raw"] = frame[c] - (0.03 if (b or test) else 0.0)
        parts.append(frame)
    pr = pd.concat(parts, ignore_index=True)
    pr.insert(0, "row_id", np.arange(len(pr), dtype=np.int32))
    return pr


def run(pr: pd.DataFrame, cfg: dict, rho: float = 0.98, columns: dict | None = None):
    return S.build(pr, T, cfg, METHODS, ALPHA, gamma=GAMMA, rho=rho, columns=columns)


def bounds(out: pd.DataFrame, m: str) -> np.ndarray:
    return out[[f"{m}_lo", f"{m}_hi"]].to_numpy()


def kth(scores: np.ndarray) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score, written out independently of avmcp."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil((len(s) + 1) * (1 - ALPHA)))
    return float(s[k - 1])


@pytest.fixture(scope="module")
def toy(cfg: dict):
    pr = synthetic_origin()
    out, meta = run(pr, cfg)
    return pr, out, meta


def test_each_method_uses_its_own_calibration_set_and_centre(cfg: dict, toy) -> None:
    pr, out, meta = toy
    a, b, test = (pr[c].to_numpy() for c in ("in_cal_a", "in_cal_b", "in_test"))
    y, fa, fb = (pr[c].to_numpy() for c in ("y", "full_a", "full_b"))
    np.testing.assert_array_equal(out["center_a"], fa[test])
    np.testing.assert_array_equal(out["center_b"], fb[test])
    for m in METHODS:
        expected_n = int(a.sum()) if m in S.ARM_A_METHODS else int(b.sum())
        assert meta["methods"][m].get("n_cal", expected_n) == expected_n, m
    q_a, q_b = kth(np.abs(y[a] - fa[a])), kth(np.abs(y[b] - fb[b]))
    np.testing.assert_allclose(bounds(out, "scp_a"), np.c_[fa[test] - q_a, fa[test] + q_a])
    np.testing.assert_allclose(bounds(out, "scp_b"), np.c_[fb[test] - q_b, fb[test] + q_b])
    # Mondrian: one quantile per reference decile of arm B's calibration rows
    dec_b = G.assign(fb[b], G.decile_cuts(fb[b], 10))
    q_dec = np.array([kth(np.abs(y[b] - fb[b])[dec_b == j]) for j in range(10)])
    d = out["decile"].to_numpy() - 1
    np.testing.assert_allclose(
        bounds(out, "mcp_dec"), np.c_[fb[test] - q_dec[d], fb[test] + q_dec[d]]
    )
    # CQR and NCP on arm B's calibration rows
    lo, hi = pr["q05_b"].to_numpy(), pr["q95_b"].to_numpy()
    q_cqr = kth(np.maximum(lo[b] - y[b], y[b] - hi[b]))
    np.testing.assert_allclose(bounds(out, "cqr_b"), np.c_[lo[test] - q_cqr, hi[test] + q_cqr])
    # the quantile models' own interval and its median spread by decile (validated test sales)
    np.testing.assert_array_equal(out[["cqr_qlo", "cqr_qhi"]], np.c_[lo[test], hi[test]])
    valid = out["validated"].to_numpy()
    for m in S.CQR_METHODS:
        spread = meta["methods"][m]["median_quantile_spread_by_decile"]
        expected = [np.median((hi[test] - lo[test])[(d == j) & valid]) for j in range(10)]
        np.testing.assert_allclose(spread, expected)
    sig = pr["sigma_b"].to_numpy()
    q_ncp = kth(np.abs(y[b] - fb[b]) / sig[b])
    np.testing.assert_allclose(
        bounds(out, "ncp_b"), np.c_[fb[test] - q_ncp * sig[test], fb[test] + q_ncp * sig[test]]
    )
    # TCP: arm A's calibration residuals weighted by rho^(whole months before December 2020), the
    # test point weighing 1; rho = 1 gives SCP-A exactly
    d_a = pd.DatetimeIndex(pr.loc[a, "sale_date"])
    w = 0.98 ** ((2020 * 12 + 12) - (d_a.year * 12 + d_a.month)).to_numpy()
    s_a = np.abs(y[a] - fa[a])
    order = np.argsort(s_a)
    cum = np.cumsum(w[order])
    q_tcp = s_a[order][np.searchsorted(cum, (1 - ALPHA) * (cum[-1] + 1.0))]
    np.testing.assert_allclose(bounds(out, "tcp"), np.c_[fa[test] - q_tcp, fa[test] + q_tcp])
    out1, _ = run(pr, cfg, rho=1.0)
    np.testing.assert_array_equal(bounds(out1, "tcp"), bounds(out1, "scp_a"))
    assert not np.array_equal(bounds(out, "tcp"), bounds(out, "scp_a"))  # rho = 0.98 weights


def test_deciles_come_from_arm_b_calibration_predictions_not_prices(cfg: dict, toy) -> None:
    pr, out, meta = toy
    b, test = pr["in_cal_b"].to_numpy(), pr["in_test"].to_numpy()
    fb, y = pr["full_b"].to_numpy(), pr["y"].to_numpy()
    cuts = G.decile_cuts(fb[b], 10)
    np.testing.assert_allclose(meta["decile_cuts_log"], cuts)
    np.testing.assert_array_equal(out["decile"], G.assign(fb[test], cuts) + 1)
    by_price = G.assign(fb[test], G.decile_cuts(y[b], 10)) + 1
    assert (by_price != out["decile"].to_numpy()).any()  # the two groupings differ here
    # re-ordering the calibration prices, or moving the reference prediction of arm-A-only
    # calibration homes, leaves the cut points and the deciles alone
    shuffled = pr.copy()
    shuffled.loc[b, "y"] = np.random.default_rng(1).permutation(y[b])
    shuffled.loc[~b & ~test, "full_b"] += 0.7
    out2, meta2 = run(shuffled, cfg)
    assert meta2["decile_cuts_log"] == meta["decile_cuts_log"]
    np.testing.assert_array_equal(out2["decile"], out["decile"])
    # test-year predictions are assigned to deciles but never move the cut points
    lifted = pr.copy()
    lifted.loc[test, "full_b"] += 0.7
    out3, meta3 = run(lifted, cfg)
    assert meta3["decile_cuts_log"] == meta["decile_cuts_log"]
    assert out3["decile"].mean() > out["decile"].mean()


def test_quantiles_never_move_with_test_year_prices_except_aci(cfg: dict, toy) -> None:
    pr, out, _ = toy
    test = pr["in_test"].to_numpy()
    moved = pr.copy()
    moved.loc[test, "y"] = moved.loc[test, "y"] + 3.0  # every test sale far above its interval
    out2, _ = run(moved, cfg)
    for m in NON_ACI:
        np.testing.assert_array_equal(bounds(out2, m), bounds(out, m), err_msg=m)
    for c in ("decile", "center_a", "center_b"):
        np.testing.assert_array_equal(out2[c], out[c])
    assert not np.array_equal(bounds(out2, "aci_dec"), bounds(out, "aci_dec"))


def test_aci_learns_only_from_validated_sales_with_a_one_month_lag(cfg: dict, toy) -> None:
    pr, out, _ = toy
    test, valid = pr["in_test"].to_numpy(), pr["validated"].to_numpy()
    month = pd.DatetimeIndex(pr["sale_date"]).month.to_numpy()
    flagged = pr.copy()
    flagged.loc[test & ~valid, "y"] += 3.0
    out_f, _ = run(flagged, cfg)
    np.testing.assert_array_equal(bounds(out_f, "aci_dec"), bounds(out, "aci_dec"))
    m = 4  # April's validated sales all miss: alpha moves from June (m + 2) on, not before
    april = pr.copy()
    april.loc[test & valid & (month == m), "y"] += 3.0
    out_m, _ = run(april, cfg)
    before = out["month"].to_numpy() < m + 2
    np.testing.assert_array_equal(bounds(out_m, "aci_dec")[before], bounds(out, "aci_dec")[before])
    june = out["month"].to_numpy() == m + 2
    assert (bounds(out_m, "aci_dec")[june] != bounds(out, "aci_dec")[june]).any()
    # flagged sales get the same monthly quantile as validated sales of their decile
    half = out["aci_dec_hi"] - out["center_b"]
    spread = half.groupby([out["decile"], out["month"]]).agg(lambda s: s.max() - s.min())
    assert float(spread.max()) < 1e-12


def test_arm_a_and_arm_b_methods_ignore_the_other_arms_calibration_rows(cfg: dict, toy) -> None:
    pr, out, _ = toy
    a, b = pr["in_cal_a"].to_numpy(), pr["in_cal_b"].to_numpy()
    for only, unaffected, affected in (
        (b & ~a, S.ARM_A_METHODS, "scp_b"),
        (a & ~b, ARM_B_METHODS, "scp_a"),
    ):
        changed = pr.copy()
        resid = changed.loc[only, "y"] - changed.loc[only, "full_b"]
        changed.loc[only, "y"] = changed.loc[only, "full_b"] + 3.0 * resid
        out2, _ = run(changed, cfg)
        for m in unaffected:
            np.testing.assert_array_equal(bounds(out2, m), bounds(out, m), err_msg=m)
        assert not np.array_equal(bounds(out2, affected), bounds(out, affected))


def test_robustness_variants_keep_the_reference_deciles(cfg: dict, toy) -> None:
    pr, out, meta = toy
    test = pr["in_test"].to_numpy()
    for columns in (S.R2_COLUMNS, S.R3_COLUMNS):
        out2, meta2 = run(pr, cfg, columns=columns)
        np.testing.assert_array_equal(out2["decile"], out["decile"])
        assert meta2["decile_cuts_log"] == meta["decile_cuts_log"]
        np.testing.assert_array_equal(out2["center_a"], pr.loc[test, columns["a"]])
        np.testing.assert_array_equal(out2["center_b"], pr.loc[test, columns["b"]])
    assert S.R2_COLUMNS["a"] == "full_a_raw" and S.R3_COLUMNS["b"] == "basic_b"
    with pytest.raises(ValueError, match="decile reference"):
        S.variant_columns(ref="full_a")
    with pytest.raises(ValueError, match="unknown"):
        S.variant_columns(centre="full_a")


def test_build_refuses_flagged_or_late_calibration_rows(cfg: dict, toy) -> None:
    pr = toy[0]
    bad = pr.copy()
    bad.loc[bad.index[bad["in_cal_b"]][0], "validated"] = False
    with pytest.raises(AssertionError, match="validated"):
        run(bad, cfg)
    late = pr.copy()
    late.loc[late.index[late["in_cal_a"]][0], "sale_date"] = pd.Timestamp(f"{T}-01-05")
    with pytest.raises(AssertionError, match="precede"):
        run(late, cfg)
