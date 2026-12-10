"""Cross-check of the in-house conformal code against MAPIE and crepes (build spec 6.1 and 11.3).

On the same simulated scores, `avmcp.conformal` must give the same intervals as two independent
libraries: split conformal against MAPIE (`SplitConformalRegressor`) and crepes
(`ConformalRegressor`), conformalized quantile regression against MAPIE
(`ConformalizedQuantileRegressor`), and normalized and Mondrian split conformal against crepes.
The libraries are an optional extra (`uv sync --extra crosscheck`, as CI does); without them the
tests skip.

Rank conventions. The in-house quantile is the ceil((n+1)(1-alpha))-th smallest score. MAPIE 1.6
computes the same rank (level ceil((1-alpha)(n+1))/n with numpy's "lower" method). crepes 0.9 takes
the int((1 - confidence)(n+1))-th largest score, which is the same rank unless (n+1)(1-alpha) is a
whole number: floating-point error in 1 - 0.9 then moves crepes one rank up. The calibration sizes
below avoid that case, and `test_rank_boundary_is_the_only_difference` shows it.
"""

from __future__ import annotations

import numpy as np
import pytest

from avmcp import conformal as C

mapie_regression = pytest.importorskip("mapie.regression")
crepes = pytest.importorskip("crepes")

from sklearn.base import BaseEstimator, RegressorMixin  # noqa: E402

ALPHA = 0.10


class Column(RegressorMixin, BaseEstimator):
    """A 'fitted' regressor that returns one column of X: precomputed predictions."""

    def __init__(self, j: int = 0) -> None:
        self.j = j

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, self.j]


def simulate(n: int, seed: int) -> dict[str, np.ndarray]:
    """Heteroscedastic data with point, quantile and scale predictions (no crossing quantiles)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    sd = 0.1 + 0.4 * x
    y = 12 + x + sd * rng.standard_normal(n)
    yhat = 12 + x + 0.05 * rng.standard_normal(n)
    sigma = sd * rng.uniform(0.8, 1.2, n)
    lo = yhat - 1.5 * sigma
    hi = yhat + 1.5 * sigma
    return {"x": x, "y": y, "yhat": yhat, "sigma": sigma, "lo": lo, "hi": hi}


@pytest.fixture(scope="module")
def data() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    return simulate(1000, 1), simulate(400, 2)


def test_split_conformal_matches_mapie_and_crepes(data) -> None:
    cal, test = data
    q = C.conformal_quantile(C.abs_scores(cal["y"], cal["yhat"]), ALPHA)
    ours = np.c_[test["yhat"] - q, test["yhat"] + q]

    est = Column(0).fit(cal["yhat"][:, None])
    scr = mapie_regression.SplitConformalRegressor(
        estimator=est, confidence_level=1 - ALPHA, conformity_score="absolute", prefit=True
    )
    scr.conformalize(cal["yhat"][:, None], cal["y"])
    _, pis = scr.predict_interval(test["yhat"][:, None])
    np.testing.assert_allclose(pis[:, :, 0], ours, rtol=0, atol=1e-12)

    cr = crepes.ConformalRegressor().fit(cal["y"] - cal["yhat"])
    np.testing.assert_allclose(
        cr.predict_int(test["yhat"], confidence=1 - ALPHA), ours, rtol=0, atol=1e-12
    )


def test_cqr_matches_mapie(data) -> None:
    cal, test = data
    s = C.cqr_scores(cal["y"], cal["lo"], cal["hi"])
    q = C.conformal_quantile(s, ALPHA)
    lo_t, hi_t = C.cqr_bounds(test["lo"], test["hi"])
    ours = np.c_[lo_t - q, hi_t + q]

    X_cal = np.c_[cal["lo"], cal["hi"], cal["yhat"]]
    X_test = np.c_[test["lo"], test["hi"], test["yhat"]]
    ests = [Column(j).fit(X_cal) for j in range(3)]  # lower, upper, median
    cqr = mapie_regression.ConformalizedQuantileRegressor(
        estimator=ests, confidence_level=1 - ALPHA, prefit=True
    )
    cqr.conformalize(X_cal, cal["y"])
    _, pis = cqr.predict_interval(X_test, symmetric_correction=True)
    np.testing.assert_allclose(pis[:, :, 0], ours, rtol=0, atol=1e-12)


def test_normalized_conformal_matches_crepes(data) -> None:
    cal, test = data
    q = C.conformal_quantile(C.normalized_scores(cal["y"], cal["yhat"], cal["sigma"]), ALPHA)
    ours = np.c_[test["yhat"] - q * test["sigma"], test["yhat"] + q * test["sigma"]]
    cr = crepes.ConformalRegressor().fit(cal["y"] - cal["yhat"], sigmas=cal["sigma"])
    theirs = cr.predict_int(test["yhat"], sigmas=test["sigma"], confidence=1 - ALPHA)
    np.testing.assert_allclose(theirs, ours, rtol=0, atol=1e-12)


def test_mondrian_conformal_matches_crepes() -> None:
    rng = np.random.default_rng(3)
    sizes = [300, 400, 500, 1000]  # (n + 1)(1 - alpha) is never a whole number
    groups = np.repeat(np.arange(len(sizes)), sizes)
    sd = np.array([0.6, 0.3, 0.2, 0.1])[groups]
    resid = sd * rng.standard_normal(len(groups))
    q = C.mondrian_quantiles(np.abs(resid), groups, len(sizes), ALPHA)
    test_groups = rng.integers(0, len(sizes), 200)
    yhat = 12 + rng.standard_normal(200)
    ours = np.c_[yhat - q[test_groups], yhat + q[test_groups]]
    cr = crepes.ConformalRegressor().fit(resid, bins=groups)
    theirs = cr.predict_int(yhat, bins=test_groups, confidence=1 - ALPHA)
    np.testing.assert_allclose(theirs, ours, rtol=0, atol=1e-12)


def test_rank_boundary_is_the_only_difference() -> None:
    """With n = 999 calibration scores, (n + 1)(1 - alpha) = 900 exactly: the in-house quantile
    and MAPIE take the 900th smallest score, crepes the 901st."""
    cal = simulate(999, 4)
    s = np.sort(np.abs(cal["y"] - cal["yhat"]))
    assert C.conformal_quantile(s, ALPHA) == s[899]
    est = Column(0).fit(cal["yhat"][:, None])
    scr = mapie_regression.SplitConformalRegressor(
        estimator=est, confidence_level=1 - ALPHA, conformity_score="absolute", prefit=True
    )
    scr.conformalize(cal["yhat"][:, None], cal["y"])
    _, pis = scr.predict_interval(np.zeros((1, 1)))
    assert pis[0, 1, 0] == s[899]
    cr = crepes.ConformalRegressor().fit(cal["y"] - cal["yhat"])
    assert cr.predict_int(np.zeros(1), confidence=1 - ALPHA)[0, 1] == s[900]
