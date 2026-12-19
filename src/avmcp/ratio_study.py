"""Ratio-study statistics: COD, PRD, PRB and VEI (IAAO *Standard on Ratio Studies*, 2026 edition).

ratio = predicted value / sale price, both in dollars. Written from the standard's definitions
(section 11 and Appendix E for the VEI; the glossary for COD and PRB), not from CCAO code.

- COD = 100 x mean |r - median r| / median r.
- PRD = mean r / (sum of predicted values / sum of sale prices).
- PRB: the OLS slope of (r - median r) / median r on log2 of the value proxy
  0.5 x sale price + 0.5 x predicted value / median r; the percentage change in ratios when value
  doubles. Its confidence interval uses the OLS standard error with n - 2 degrees of freedom.
- VEI: sort sales by the same value proxy, split them into quantile groups by sample size (halves
  for 20-50 sales, quartiles for 51-500, deciles from 501; Hyndman-Fan type 7 positions), and take
  100 x (median ratio of the last group - median ratio of the first) / overall median ratio. The
  confidence interval follows Appendix E, step 6: the standard error of each group's median log
  ratio is sqrt(pi/2) x SD / sqrt(n), converted to the raw scale by multiplying by the group's
  median ratio, and the two are combined in quadrature.

Acceptable ranges for improved residential property in the 2026 standard (docs/prior_work.md):
COD 5.0-15.0 (the project checks COD <= 15, the bound for older or more varied stock), PRD 0.98-1.03, PRB
-0.05 to 0.05, VEI -10% to 10% (outside that range a VEI still passes if its confidence interval
overlaps the range). The standard's own examples use 90% two-sided intervals; so does this module.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

IAAO_EDITION = "IAAO Standard on Ratio Studies, approved September 2026"
COD_MAX = 15.0
PRD_RANGE = (0.98, 1.03)
PRB_RANGE = (-0.05, 0.05)
VEI_RANGE = (-10.0, 10.0)
CONFIDENCE = 0.90
SQRT_PI_OVER_2 = math.sqrt(math.pi / 2)  # about 1.2533, as in Appendix E


def _arrays(pred, sale) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred, dtype=float)
    s = np.asarray(sale, dtype=float)
    if p.ndim != 1 or p.shape != s.shape or len(p) == 0:
        raise ValueError("pred and sale must be non-empty 1-d arrays of the same length")
    if not (np.isfinite(p).all() and np.isfinite(s).all()) or (p <= 0).any() or (s <= 0).any():
        raise ValueError("pred and sale must be finite and positive")
    return p, s


def cod(pred, sale) -> float:
    p, s = _arrays(pred, sale)
    r = p / s
    med = float(np.median(r))
    return float(100.0 * np.mean(np.abs(r - med)) / med)


def prd(pred, sale) -> float:
    p, s = _arrays(pred, sale)
    return float(np.mean(p / s) / (p.sum() / s.sum()))


def value_proxy(pred, sale) -> np.ndarray:
    """Equal weight to the sale price and the predicted value scaled by the median ratio."""
    p, s = _arrays(pred, sale)
    return 0.5 * s + 0.5 * p / float(np.median(p / s))


def prb(pred, sale, confidence: float = CONFIDENCE) -> dict[str, float]:
    p, s = _arrays(pred, sale)
    n = len(p)
    r = p / s
    med = float(np.median(r))
    yv = (r - med) / med
    xv = np.log2(value_proxy(p, s))
    xc = xv - xv.mean()
    sxx = float((xc**2).sum())
    if n < 3 or sxx == 0.0:
        return {
            "prb": float("nan"),
            "se": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    slope = float((xc * (yv - yv.mean())).sum() / sxx)
    resid = yv - yv.mean() - slope * xc
    se = math.sqrt(float((resid**2).sum()) / (n - 2) / sxx)
    t = float(stats.t.ppf(0.5 + confidence / 2, n - 2))
    return {"prb": slope, "se": se, "ci_low": slope - t * se, "ci_high": slope + t * se}


def vei_group_count(n: int) -> int | None:
    """Quantile groups by sample size (Appendix E, Table E.3.1); None below 20 sales."""
    if n < 20:
        return None
    if n <= 50:
        return 2
    if n <= 500:
        return 4
    return 10


def quantile_groups(n: int, groups: int) -> np.ndarray:
    """Group number (0 = lowest) of each rank 1..n, from type-7 positions floor((n-1)p + 1)."""
    bounds = [0] + [math.floor((n - 1) * k / groups + 1) for k in range(1, groups + 1)]
    bounds[-1] = n
    out = np.empty(n, dtype=int)
    for g in range(groups):
        out[bounds[g] : bounds[g + 1]] = g
    return out


def vei(pred, sale, confidence: float = CONFIDENCE) -> dict[str, Any]:
    p, s = _arrays(pred, sale)
    n = len(p)
    g = vei_group_count(n)
    nan = float("nan")
    if g is None:
        return {
            "vei": nan,
            "ci_low": nan,
            "ci_high": nan,
            "groups": None,
            "outcome": "too few sales",
        }
    r = p / s
    med = float(np.median(r))
    order = np.argsort(value_proxy(p, s), kind="stable")
    group = np.empty(n, dtype=int)
    group[order] = quantile_groups(n, g)
    first, last = r[group == 0], r[group == g - 1]
    m_first, m_last = float(np.median(first)), float(np.median(last))
    point = 100.0 * (m_last - m_first) / med

    def se_raw(x: np.ndarray, m: float) -> float:
        return SQRT_PI_OVER_2 * float(np.std(np.log(x), ddof=1)) / math.sqrt(len(x)) * m

    se = math.sqrt(se_raw(first, m_first) ** 2 + se_raw(last, m_last) ** 2)
    z = float(stats.norm.ppf(0.5 + confidence / 2))
    lo = 100.0 * (m_last - m_first - z * se) / med
    hi = 100.0 * (m_last - m_first + z * se) / med
    return {
        "vei": point,
        "ci_low": lo,
        "ci_high": hi,
        "groups": g,
        "median_ratio_first_group": m_first,
        "median_ratio_last_group": m_last,
        "outcome": vei_outcome(point, lo, hi),
    }


def vei_outcome(point: float, lo: float, hi: float) -> str:
    """Appendix E, Table E.7.1."""
    a, b = VEI_RANGE
    if a <= point <= b:
        return "acceptable"
    if point < a and hi < a:
        return "regressive (not acceptable)"
    if point > b and lo > b:
        return "progressive (not acceptable)"
    return "acceptable (interval overlaps the range)"


def ratio_study(pred, sale, confidence: float = CONFIDENCE) -> dict[str, Any]:
    """Every statistic for one group of sales, with the IAAO checks."""
    p, s = _arrays(pred, sale)
    r = p / s
    pr = prb(p, s, confidence)
    ve = vei(p, s, confidence)
    out = {
        "n": len(p),
        "median_ratio": float(np.median(r)),
        "mean_ratio": float(np.mean(r)),
        "weighted_mean_ratio": float(p.sum() / s.sum()),
        "cod": cod(p, s),
        "prd": prd(p, s),
        "prb": pr["prb"],
        "prb_ci": [pr["ci_low"], pr["ci_high"]],
        "vei": ve["vei"],
        "vei_ci": [ve["ci_low"], ve["ci_high"]],
        "vei_groups": ve["groups"],
        "vei_outcome": ve["outcome"],
        "vei_median_ratio_first_group": ve.get("median_ratio_first_group", float("nan")),
        "vei_median_ratio_last_group": ve.get("median_ratio_last_group", float("nan")),
    }
    out["meets"] = {
        "cod": bool(out["cod"] <= COD_MAX),
        "prd": bool(PRD_RANGE[0] <= out["prd"] <= PRD_RANGE[1]),
        "prb": bool(PRB_RANGE[0] <= out["prb"] <= PRB_RANGE[1]),
        "vei": bool(ve["outcome"].startswith("acceptable")),
    }
    return out


def iaao_ranges() -> dict[str, Any]:
    return {
        "edition": IAAO_EDITION,
        "cod_max": COD_MAX,
        "cod_general_range_improved_residential": [5.0, 15.0],
        "prd_range": list(PRD_RANGE),
        "prb_range": list(PRB_RANGE),
        "vei_range_percent": list(VEI_RANGE),
        "confidence_for_prb_and_vei_intervals": CONFIDENCE,
        "note": (
            "COD, PRD and PRB are judged on the point estimate; the VEI passes inside -10% to 10%, "
            "or outside it when its interval overlaps that range (Appendix E, Table E.7.1)."
        ),
    }
