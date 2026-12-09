"""Evaluation groups that are fixed before the test year (spec 7.1; PREREGISTRATION.md 4.1).

Predicted-price deciles: one reference prediction for every method, arm B's trend-corrected yhat,
with cut points from its predictions on arm B's calibration set (July-December of t-1). Test-year
deciles can be unequal in size; that is part of the market shift.
"""

from __future__ import annotations

import numpy as np


def decile_cuts(reference_calibration: np.ndarray, groups: int = 10) -> np.ndarray:
    """The groups-1 inner cut points of the reference prediction on the calibration set."""
    ref = np.asarray(reference_calibration, dtype=float)
    if ref.ndim != 1 or len(ref) < groups or not np.isfinite(ref).all():
        raise ValueError("need a finite 1-d calibration reference with at least `groups` values")
    return np.quantile(ref, np.arange(1, groups) / groups)


def assign(reference: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Group index 0..len(cuts) (0 = cheapest); a value equal to a cut point goes up."""
    return np.searchsorted(
        np.asarray(cuts, dtype=float), np.asarray(reference, dtype=float), side="right"
    )
