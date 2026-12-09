"""Coverage, one-sided misses, widths and the interval score (spec 7.2; PREREGISTRATION.md 4.2).

All in log price. A sale is covered when lower <= y <= upper; below the interval (y < lower) means
the interval over-valued the home, above (y > upper) means it under-valued it. The relative dollar
width is (exp(upper) - exp(lower)) / exp(center), where the center is the method's own
trend-corrected point prediction (arm A's for SCP-A and TCP, arm B's for every arm-B method).
The interval score (Gneiting & Raftery 2007; Amendment 1, item 4) is
(u - l) + (2/alpha)(l - y)1[y < l] + (2/alpha)(y - u)1[y > u].
"""

from __future__ import annotations

from typing import Any

import numpy as np


def interval_rows(
    y: np.ndarray, lower: np.ndarray, upper: np.ndarray, center: np.ndarray, alpha: float
) -> dict[str, np.ndarray]:
    """Per-sale indicators and widths."""
    y, lo, hi, c = (np.asarray(v, dtype=float) for v in (y, lower, upper, center))
    if not (lo <= hi).all():
        raise ValueError("lower bound above upper bound")
    below, above = y < lo, y > hi
    with np.errstate(over="ignore", invalid="ignore"):
        rel = (np.exp(hi) - np.exp(lo)) / np.exp(c)
        score = (
            (hi - lo)
            + (2.0 / alpha) * np.where(below, lo - y, 0.0)
            + (2.0 / alpha) * np.where(above, y - hi, 0.0)
        )
    return {
        "covered": ~below & ~above,
        "below": below,
        "above": above,
        "log_width": hi - lo,
        "rel_width": rel,
        "interval_score": score,
    }


def summarize(rows: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, Any]:
    """Coverage, miss shares, widths and mean interval score over the selected sales."""
    m = np.ones(len(rows["covered"]), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "coverage": float(rows["covered"][m].mean()),
        "below": float(rows["below"][m].mean()),
        "above": float(rows["above"][m].mean()),
        "median_log_width": float(np.median(rows["log_width"][m])),
        "mean_log_width": float(np.mean(rows["log_width"][m])),
        "median_rel_width": float(np.median(rows["rel_width"][m])),
        "mean_interval_score": float(np.mean(rows["interval_score"][m])),
    }


def by_group(
    rows: dict[str, np.ndarray],
    groups: np.ndarray,
    labels: list[int] | np.ndarray,
    mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """`summarize` for each group label (in the given order), restricted to `mask`."""
    g = np.asarray(groups)
    base = np.ones(len(g), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    return [{"group": int(lab), **summarize(rows, base & (g == lab))} for lab in labels]


def worst_group(
    groups: list[dict[str, Any]], min_n: int, key: str = "coverage"
) -> dict[str, Any] | None:
    """The group with the lowest `key` among groups with at least `min_n` sales (spec 7.2)."""
    eligible = [g for g in groups if g.get("n", 0) >= min_n]
    return min(eligible, key=lambda g: g[key]) if eligible else None
