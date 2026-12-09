"""Synthetic heteroscedastic regression with drift, for the conformal tests and CI (no real data).

`heteroscedastic` draws y = x + sigma(x) * eps with x ~ U(0, 1) and a noise scale that grows with x
(the analogue of noisier cheap homes is just the reverse ordering, which changes nothing here), and
returns the true mean and scale so tests can use known or deliberately misspecified predictors.
`grouped` draws a fixed number of rows per group with a group-specific scale, for Mondrian tests.
`drifting_months` draws monthly batches whose noise scale changes over time, for ACI tests.
"""

from __future__ import annotations

import numpy as np


def heteroscedastic(
    n: int, rng: np.random.Generator, base: float = 0.2, slope: float = 1.0
) -> dict[str, np.ndarray]:
    x = rng.uniform(0.0, 1.0, n)
    sigma = base + slope * x
    y = x + sigma * rng.standard_normal(n)
    return {"x": x, "y": y, "mean": x, "sigma": sigma}


def grouped(
    n_per_group: int, scales: list[float], rng: np.random.Generator
) -> dict[str, np.ndarray]:
    g = np.repeat(np.arange(len(scales)), n_per_group)
    sigma = np.asarray(scales, dtype=float)[g]
    y = sigma * rng.standard_normal(len(g))
    return {"group": g, "y": y, "mean": np.zeros(len(g)), "sigma": sigma}


def drifting_months(
    n_months: int, per_month: int, start: float, end: float, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Monthly batches of absolute residuals whose scale moves linearly from `start` to `end`."""
    month = np.repeat(np.arange(1, n_months + 1), per_month)
    scale = np.linspace(start, end, n_months)[month - 1]
    return {"month": month, "score": np.abs(scale * rng.standard_normal(len(month)))}
