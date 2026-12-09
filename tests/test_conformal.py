"""Conformal methods on simulated data (spec 11.3): finite-sample coverage of SCP, NCP and CQR,
per-group coverage of Mondrian, the weighted quantile against brute force, TCP weights and the
registered monthly ACI update (hand example, clipping, lag, long-run miss rate under drift)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from avmcp import conformal as C
from avmcp import simulate as SIM

ALPHA = 0.10
SIMS = 300
N_CAL = 199  # 1 / (n + 1) = 0.005
N_TEST = 500
TOL = 0.006  # about four Monte Carlo standard errors of the mean coverage over 300 simulations


def test_conformal_rank_and_quantile() -> None:
    assert C.conformal_rank(199, 0.10) == 180  # (n + 1)(1 - alpha) = 180 exactly
    assert C.conformal_rank(9, 0.10) == 9
    assert C.conformal_rank(8, 0.10) == 9  # > n, so the quantile is infinite
    s = np.arange(1.0, 200.0)[::-1]  # 199 scores, unsorted
    assert C.conformal_quantile(s, 0.10) == 180.0
    assert C.conformal_quantile(np.arange(8.0), 0.10) == np.inf
    assert C.conformal_quantile(np.array([]), 0.10) == np.inf
    assert C.sorted_quantile(np.sort(s), 0.10) == 180.0
    with pytest.raises(ValueError):
        C.conformal_quantile(s, 1.0)
    with pytest.raises(ValueError):
        C.conformal_quantile(np.array([1.0, np.nan]), 0.1)


def _coverages(method: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(SIMS)
    for i in range(SIMS):
        cal = SIM.heteroscedastic(N_CAL, rng)
        test = SIM.heteroscedastic(N_TEST, rng)
        if method == "scp":
            q = C.conformal_quantile(C.abs_scores(cal["y"], cal["mean"]), ALPHA)
            covered = C.abs_scores(test["y"], test["mean"]) <= q
        elif method == "ncp":  # a misspecified scale still gives valid marginal coverage
            sig_c, sig_t = 0.5 + 0.5 * cal["x"], 0.5 + 0.5 * test["x"]
            q = C.conformal_quantile(C.normalized_scores(cal["y"], cal["mean"], sig_c), ALPHA)
            covered = np.abs(test["y"] - test["mean"]) <= q * sig_t
        else:  # CQR with misspecified, sometimes crossing quantile predictions

            def quantiles(d: dict) -> tuple[np.ndarray, np.ndarray]:
                lo, hi = d["mean"] - 1.0 * d["sigma"], d["mean"] + 1.3 * d["sigma"]
                swap = d["x"] < 0.05
                return np.where(swap, hi, lo), np.where(swap, lo, hi)

            q = C.conformal_quantile(C.cqr_scores(cal["y"], *quantiles(cal)), ALPHA)
            lo, hi = C.cqr_bounds(*quantiles(test))
            covered = (test["y"] >= lo - q) & (test["y"] <= hi + q)
        out[i] = covered.mean()
    return out


@pytest.mark.parametrize("method", ["scp", "ncp", "cqr"])
def test_marginal_coverage_on_exchangeable_data(method: str) -> None:
    cov = _coverages(method, seed={"scp": 1, "ncp": 2, "cqr": 3}[method])
    lo, hi = 1 - ALPHA, 1 - ALPHA + 1 / (N_CAL + 1)
    assert lo - TOL <= cov.mean() <= hi + TOL, cov.mean()


def test_mondrian_is_near_nominal_in_every_group_while_pooled_scp_is_not() -> None:
    rng = np.random.default_rng(4)
    scales = [0.3, 0.6, 1.0, 2.0, 4.0]
    mond, pooled = np.empty((SIMS, len(scales))), np.empty((SIMS, len(scales)))
    for i in range(SIMS):
        cal, test = SIM.grouped(N_CAL, scales, rng), SIM.grouped(200, scales, rng)
        s_cal = C.abs_scores(cal["y"], cal["mean"])
        s_test = C.abs_scores(test["y"], test["mean"])
        qg = C.mondrian_quantiles(s_cal, cal["group"], len(scales), ALPHA)
        q = C.conformal_quantile(s_cal, ALPHA)
        for j in range(len(scales)):
            m = test["group"] == j
            mond[i, j] = (s_test[m] <= qg[j]).mean()
            pooled[i, j] = (s_test[m] <= q).mean()
    avg = mond.mean(axis=0)
    assert (avg >= 1 - ALPHA - TOL).all() and (avg <= 1 - ALPHA + 1 / (N_CAL + 1) + TOL).all(), avg
    # the reason for tier-aware methods: one global quantile under-covers the noisiest group
    assert pooled.mean(axis=0)[-1] < 0.80 and pooled.mean(axis=0)[0] > 0.97


def _brute_force(scores: np.ndarray, w: np.ndarray, alpha: float, tw: float) -> float:
    total = w.sum() + tw
    for s in np.unique(scores):  # ascending
        if w[scores <= s].sum() >= (1 - alpha) * total - 1e-9 * total:
            return float(s)
    return float("inf")


@pytest.mark.parametrize("seed", range(20))
def test_weighted_quantile_matches_brute_force(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(1, 60))
    scores = np.round(rng.exponential(1.0, n), 1)  # rounding creates ties
    w = rng.uniform(0.0, 2.0, n) * (rng.random(n) < 0.9)  # some zero weights
    for alpha in (0.05, 0.10, 0.37):
        for tw in (0.0, 1.0, 3.5):
            assert C.weighted_quantile(scores, w, alpha, tw) == _brute_force(scores, w, alpha, tw)


def test_unit_weights_give_the_split_conformal_quantile() -> None:
    rng = np.random.default_rng(7)
    for n in (5, 9, 50, 199, 1000):
        s = rng.normal(size=n) ** 2
        assert C.weighted_quantile(s, np.ones(n), ALPHA) == C.conformal_quantile(s, ALPHA)
    assert C.weighted_quantile(np.array([1.0, 2.0]), np.array([1.0, 1.0]), ALPHA) == np.inf


def test_tcp_weights_count_whole_months_to_december() -> None:
    last = pd.Timestamp("2020-12-31")
    dates = pd.DatetimeIndex(["2020-12-01", "2020-11-30", "2020-01-15", "2017-01-01"])
    assert C.months_before(dates, last).tolist() == [0, 1, 11, 47]
    assert np.allclose(C.tcp_weights(dates, last, 0.9), 0.9 ** np.array([0, 1, 11, 47]))
    assert (C.tcp_weights(dates, last, 1.0) == 1.0).all()
    with pytest.raises(ValueError):
        C.months_before(pd.DatetimeIndex(["2021-01-01"]), last)
    with pytest.raises(ValueError):
        C.tcp_weights(dates, last, 1.2)
    assert C.effective_size(np.ones(10)) == pytest.approx(10.0)


def test_aci_hand_example() -> None:
    cal = np.arange(1.0, 100.0)  # 99 scores: q(alpha) is the ceil(100 (1 - alpha))-th score
    # month 1: two sales, one miss (95 > 90); month 2: none; month 3: one covered sale
    path = C.aci_monthly(
        cal, np.array([95.0, 10.0, 1.0]), np.array([1, 1, 3]), 0.10, 0.10, n_months=5
    )
    # Jan and Feb keep alpha; March learns from January (miss 0.5): 0.1 + 0.1 (0.1 - 0.5) = 0.06;
    # April's newest known month (February) has no sales, so no update; May learns from March.
    assert np.allclose(path.alpha, [0.10, 0.10, 0.06, 0.06, 0.07])
    assert path.q.tolist() == [90.0, 90.0, 94.0, 94.0, 93.0]
    assert path.n.tolist() == [2, 0, 1, 0, 0]
    assert path.miss[0] == 0.5 and np.isnan(path.miss[1]) and path.miss[2] == 0.0
    # gamma = 0 is the static Mondrian quantile
    static = C.aci_monthly(cal, np.array([95.0]), np.array([1]), 0.10, 0.0, n_months=4)
    assert (static.q == C.conformal_quantile(cal, 0.10)).all()


def test_aci_clips_alpha() -> None:
    cal = np.arange(1.0, 1000.0)
    every_miss = C.aci_monthly(cal, np.full(12, 1e6), np.arange(1, 13), 0.10, 5.0)
    assert every_miss.alpha.min() == 0.005
    never_miss = C.aci_monthly(cal, np.zeros(12), np.arange(1, 13), 0.10, 5.0)
    assert never_miss.alpha.max() == 0.5
    with pytest.raises(ValueError):
        C.aci_monthly(cal, np.zeros(1), np.array([13]), 0.10, 0.1)


def test_aci_long_run_miss_rate_approaches_alpha_under_drift() -> None:
    rng = np.random.default_rng(11)
    cal = np.abs(rng.standard_normal(5000))  # calibrated when the noise scale is 1
    d = SIM.drifting_months(600, 100, 1.0, 1.5, rng)  # the scale then drifts up by half
    aci = C.aci_monthly(cal, d["score"], d["month"], ALPHA, 0.1, n_months=600)
    static = C.aci_monthly(cal, d["score"], d["month"], ALPHA, 0.0, n_months=600)
    assert abs(np.nanmean(aci.miss) - ALPHA) < 0.02, np.nanmean(aci.miss)
    assert np.nanmean(static.miss) > 0.15


def test_score_helpers() -> None:
    lo, hi = C.cqr_bounds(np.array([1.0, 3.0]), np.array([2.0, 0.0]))
    assert lo.tolist() == [1.0, 0.0] and hi.tolist() == [2.0, 3.0]
    assert C.cqr_scores(
        np.array([1.5, 4.0, -1.0]), np.array([1.0] * 3), np.array([2.0] * 3)
    ).tolist() == [
        -0.5,
        2.0,
        2.0,
    ]
    with pytest.raises(ValueError):
        C.normalized_scores(np.ones(2), np.zeros(2), np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        C.mondrian_quantiles(np.ones(3), np.array([0, 1, 2]), 2, 0.1)
    # 10 scores per group: rank ceil(11 x 0.9) = 10; an empty group gets +inf
    q = C.mondrian_quantiles(np.arange(1.0, 21.0), np.repeat([0, 1], 10), 3, 0.10)
    assert q.tolist() == [10.0, 20.0, np.inf]
