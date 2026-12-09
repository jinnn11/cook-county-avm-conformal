"""Conformal interval methods (spec section 6.3; PREREGISTRATION.md section 3).

Pure functions on scores and predictions in log price: nothing here reads data or fits a model.

- `conformal_quantile`: the ceil((n+1)(1-alpha))-th smallest of n calibration scores, or +inf when
  that rank exceeds n (the finite-sample split-conformal quantile).
- Scores: `abs_scores` (SCP, Mondrian, ACI), `normalized_scores` (NCP: |y - yhat| / sigma-hat) and
  `cqr_scores` (CQR: max(qlo - y, y - qhi), after re-sorting crossing quantiles).
- `mondrian_quantiles`: one conformal quantile per group, from that group's calibration scores.
- `weighted_quantile`: the smallest score whose weighted share, out of the calibration weight plus
  the test point's weight, reaches 1 - alpha (Tibshirani et al. 2019; Barber et al. 2023); +inf if
  none does. With unit weights it equals `conformal_quantile`.
- `tcp_weights`: rho ** k, where k is the number of whole calendar months from a calibration sale's
  month to the last month of the window (TCP; rho = 1 gives unit weights, i.e. split conformal).
- `aci_monthly`: the registered monthly adaptive update (Gibbs & Candes 2021) with a one-month
  reporting lag, for one group.

Intervals are closed: a sale is covered when lower <= y <= upper, which for absolute scores is
score <= q. Ranks and weighted shares use a tolerance of 1e-9 so that floating error in
(n+1)(1-alpha) never moves a rank (for example 200 x 0.9 must give rank 180, not 181).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_TOL = 1e-9


def _check_alpha(alpha: float) -> float:
    a = float(alpha)
    if not 0.0 < a < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return a


def _finite_1d(values: np.ndarray, name: str) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.ndim != 1:
        raise ValueError(f"{name} must be 1-d")
    if not np.isfinite(v).all():
        raise ValueError(f"{name} must be finite")
    return v


def conformal_rank(n: int, alpha: float) -> int:
    """ceil((n + 1)(1 - alpha)): the rank of the split-conformal quantile among n scores."""
    return int(np.ceil((int(n) + 1) * (1.0 - _check_alpha(alpha)) - _TOL))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf if that rank exceeds n (or n = 0)."""
    s = _finite_1d(scores, "scores")
    k = conformal_rank(len(s), alpha)
    if k > len(s):
        return float("inf")
    return float(np.partition(s, k - 1)[k - 1])


def sorted_quantile(sorted_scores: np.ndarray, alpha: float) -> float:
    """`conformal_quantile` for scores already sorted ascending (used inside loops)."""
    k = conformal_rank(len(sorted_scores), alpha)
    return float("inf") if k > len(sorted_scores) else float(sorted_scores[k - 1])


# ----------------------------------------------------------------------------- scores


def abs_scores(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(y, dtype=float) - np.asarray(yhat, dtype=float))


def normalized_scores(y: np.ndarray, yhat: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sig = np.asarray(sigma, dtype=float)
    if not (sig > 0).all():
        raise ValueError("sigma-hat must be positive")
    return abs_scores(y, yhat) / sig


def cqr_bounds(qlo: np.ndarray, qhi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper quantile predictions, re-sorted where they cross (decision 22)."""
    lo, hi = np.asarray(qlo, dtype=float), np.asarray(qhi, dtype=float)
    return np.minimum(lo, hi), np.maximum(lo, hi)


def cqr_scores(y: np.ndarray, qlo: np.ndarray, qhi: np.ndarray) -> np.ndarray:
    """max(qlo - y, y - qhi) (Romano et al. 2019); negative when y is strictly inside."""
    lo, hi = cqr_bounds(qlo, qhi)
    yy = np.asarray(y, dtype=float)
    return np.maximum(lo - yy, yy - hi)


# --------------------------------------------------------------------------- mondrian


def mondrian_quantiles(
    scores: np.ndarray, groups: np.ndarray, n_groups: int, alpha: float
) -> np.ndarray:
    """One conformal quantile per group 0..n_groups-1 (+inf for a group without scores)."""
    s = _finite_1d(scores, "scores")
    g = np.asarray(groups)
    if len(g) != len(s):
        raise ValueError("scores and groups differ in length")
    if len(g) and (g.min() < 0 or g.max() >= n_groups):
        raise ValueError("group index outside [0, n_groups)")
    return np.array([conformal_quantile(s[g == j], alpha) for j in range(int(n_groups))])


# --------------------------------------------------------------------------- weighted


def weighted_quantile(
    scores: np.ndarray, weights: np.ndarray, alpha: float, test_weight: float = 1.0
) -> float:
    """Smallest score s with sum(w[scores <= s]) >= (1 - alpha)(sum(w) + test_weight).

    The test point's own weight sits at +inf (Tibshirani et al. 2019), so the result is +inf when
    the calibration weight alone cannot reach the level.
    """
    s = _finite_1d(scores, "scores")
    w = _finite_1d(weights, "weights")
    if len(w) != len(s):
        raise ValueError("scores and weights differ in length")
    if (w < 0).any() or test_weight < 0:
        raise ValueError("weights must be non-negative")
    if len(s) == 0:
        return float("inf")
    order = np.argsort(s, kind="stable")
    cum = np.cumsum(w[order])
    total = cum[-1] + float(test_weight)
    target = (1.0 - _check_alpha(alpha)) * total
    idx = int(np.searchsorted(cum, target - _TOL * max(total, 1.0), side="left"))
    return float("inf") if idx >= len(s) else float(s[order][idx])


def months_before(dates: pd.DatetimeIndex | pd.Series, last: pd.Timestamp) -> np.ndarray:
    """Whole calendar months from each date's month to `last`'s month (0 = the same month)."""
    d = pd.DatetimeIndex(dates)
    e = pd.Timestamp(last)
    k = np.asarray((e.year * 12 + e.month) - (d.year * 12 + d.month), dtype=int)
    if (k < 0).any():
        raise ValueError("a calibration sale lies after the window's last month")
    return k


def tcp_weights(dates: pd.DatetimeIndex | pd.Series, last: pd.Timestamp, rho: float) -> np.ndarray:
    """rho ** (months before the window's last month): time-decay weights (Barber et al. 2023)."""
    if not 0.0 < float(rho) <= 1.0:
        raise ValueError("rho must be in (0, 1]")
    return float(rho) ** months_before(dates, last)


def effective_size(weights: np.ndarray) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2 of a weighted calibration set."""
    w = np.asarray(weights, dtype=float)
    return float(w.sum() ** 2 / np.square(w).sum()) if len(w) else 0.0


# -------------------------------------------------------------------------------- ACI


@dataclass(frozen=True)
class AciPath:
    """One group's monthly ACI path: alpha, quantile, sales and miss rate per month (1..n)."""

    alpha: np.ndarray
    q: np.ndarray
    n: np.ndarray
    miss: np.ndarray  # nan for a month without sales


def aci_monthly(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    test_months: np.ndarray,
    alpha: float,
    gamma: float,
    clip: tuple[float, float] = (0.005, 0.5),
    lag: int = 1,
    n_months: int = 12,
) -> AciPath:
    """Adaptive conformal inference for one group, updated once a month.

    alpha(m) = alpha for the first lag + 1 months (January and February with a one-month lag);
    after that alpha(m) = clip(alpha(m-1) + gamma * (alpha - miss(m-lag-1))), where miss(j) is the
    share of month j's test sales with score > q(j). With a one-month reporting lag, month m-1 is
    not yet known when month m starts, so the newest known month is m-2. A month without sales
    gives no update (alpha(m) = alpha(m-1)). q(m) is the conformal quantile of the group's
    calibration scores at level 1 - alpha(m). gamma = 0 gives the static Mondrian quantile.
    `test_scores` must be the sales the update learns from (validated test sales); the returned q
    applies to every sale of the group in that month.
    """
    a0 = _check_alpha(alpha)
    lo, hi = float(clip[0]), float(clip[1])
    if not 0.0 < lo <= a0 <= hi < 1.0:
        raise ValueError("need 0 < clip low <= alpha <= clip high < 1")
    if gamma < 0 or lag < 0:
        raise ValueError("gamma and lag must be non-negative")
    cal = np.sort(_finite_1d(cal_scores, "cal_scores"))
    ts = _finite_1d(test_scores, "test_scores")
    tm = np.asarray(test_months, dtype=int)
    if len(tm) != len(ts):
        raise ValueError("test scores and months differ in length")
    if len(tm) and (tm.min() < 1 or tm.max() > n_months):
        raise ValueError("test months must lie in 1..n_months")
    alphas, qs = np.empty(n_months), np.empty(n_months)
    counts = np.bincount(tm - 1, minlength=n_months)[:n_months] if len(tm) else np.zeros(n_months)
    miss = np.full(n_months, np.nan)
    for i in range(n_months):
        src = i - lag - 1  # index of the newest month whose outcomes are known
        if src < 0:
            a = a0
        elif counts[src] > 0:
            a = float(np.clip(alphas[i - 1] + gamma * (a0 - miss[src]), lo, hi))
        else:
            a = alphas[i - 1]
        alphas[i] = a
        qs[i] = sorted_quantile(cal, a)
        rows = tm == i + 1
        if counts[i] > 0:
            miss[i] = float(np.mean(ts[rows] > qs[i]))
    return AciPath(alpha=alphas, q=qs, n=np.asarray(counts, dtype=int), miss=miss)
