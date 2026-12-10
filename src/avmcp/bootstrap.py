"""Paired block bootstrap (spec section 7.3; PREREGISTRATION.md section 6).

A block is one neighbourhood in one sale month of a test year (primary), or one neighbourhood in a
whole test year (the coarser sensitivity check). Each replicate draws, within every stratum (test
year), as many blocks as the stratum has, uniformly with replacement; a drawn block brings all of
its sales. Pooled statistics add the strata, so the pooled resample is stratified by year.

Every statistic is computed from the same draws, so differences between methods (or between a
robustness variant and the primary run on the same sales) are paired. The draws depend only on the
config seed, a purpose string and the stratum, so a rerun on any machine gives the same replicates.

Fast path (spec 7.3): for each stratum, sum each value (sales, covered sales, misses below and
above, log widths, interval scores) over the rows of each block and group, then multiply the
replicates' block counts (replicates x blocks) by these sums (blocks x columns). Coverage, miss
shares and mean widths are ratios of such sums. Medians are not sums: `weighted_median` takes row
weights from `row_weights`, for the few medians that get a CI.

The bootstrap resamples test sales only: fitted models and calibration quantiles are held fixed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

CHUNK = 250  # replicates per matrix product, to bound memory


def purpose_key(purpose: str) -> int:
    """A stable 63-bit integer from a purpose string (part of every draw's seed)."""
    return int.from_bytes(hashlib.sha256(purpose.encode()).digest()[:8], "big") >> 1


class BlockBootstrap:
    """Block counts for `replicates` resamples of the blocks within each stratum.

    `strata` and `blocks` label every row; a block label only needs to be unique within its
    stratum. The counts are drawn once, here, and reused for every statistic (paired comparisons).
    """

    def __init__(
        self,
        strata: np.ndarray,
        blocks: np.ndarray,
        replicates: int,
        seed: int,
        purpose: str,
    ) -> None:
        strata = np.asarray(strata)
        blocks = np.asarray(blocks)
        if strata.shape != blocks.shape or strata.ndim != 1:
            raise ValueError("strata and blocks must be 1-d arrays of the same length")
        if replicates < 1:
            raise ValueError("need at least one replicate")
        self.replicates = int(replicates)
        self.seed = int(seed)
        self.purpose = str(purpose)
        self.n_rows = len(strata)
        self.strata: list = sorted(np.unique(strata).tolist())
        self.rows: dict = {}
        self.block_index: dict = {}
        self.n_blocks: dict = {}
        self.counts: dict = {}
        for s in self.strata:
            rows = np.flatnonzero(strata == s)
            _, inv = np.unique(blocks[rows], return_inverse=True)
            nb = int(inv.max()) + 1
            self.rows[s] = rows
            self.block_index[s] = inv.astype(np.int64)
            self.n_blocks[s] = nb
            self.counts[s] = self._draw(s, nb)

    def _draw(self, stratum, nb: int) -> np.ndarray:
        """(replicates, blocks) counts: nb blocks drawn uniformly with replacement, per replicate."""
        ss = np.random.SeedSequence([self.seed, purpose_key(self.purpose), int(stratum)])
        rng = np.random.default_rng(ss)
        out = np.empty((self.replicates, nb), dtype=np.uint16)
        for start in range(0, self.replicates, CHUNK):
            r = min(CHUNK, self.replicates - start)
            idx = rng.integers(0, nb, size=(r, nb))
            flat = (np.arange(r)[:, None] * nb + idx).ravel()
            c = np.bincount(flat, minlength=r * nb).reshape(r, nb)
            if c.max() >= np.iinfo(np.uint16).max:  # pragma: no cover - needs ~65k draws of a block
                raise OverflowError("block count does not fit uint16")
            out[start : start + r] = c
        return out

    @property
    def periods(self) -> list[str]:
        """Stratum labels as strings, then "pooled"."""
        return [str(s) for s in self.strata] + ["pooled"]

    def row_weights(self, chunk: int = 50) -> Iterator[tuple[int, np.ndarray]]:
        """(first replicate, (r, n_rows) float32 weights): each row gets its block's count, so the
        rows of one block always carry the same weight. Rows outside every stratum get 0."""
        for start in range(0, self.replicates, chunk):
            r = min(chunk, self.replicates - start)
            w = np.zeros((r, self.n_rows), dtype=np.float32)
            for s in self.strata:
                w[:, self.rows[s]] = self.counts[s][start : start + r][:, self.block_index[s]]
            yield start, w

    def sums(self, label_sets: Sequence[tuple[np.ndarray, int]], values: Sequence[np.ndarray]):
        """Sums of each value over the rows of each label, for every stratum, the pooled sample
        and every replicate.

        `label_sets` holds (labels, n_labels) pairs: labels in [0, n_labels) or -1 for rows left
        out; each set is a partition of (some of) the rows, and the sets are concatenated along the
        label axis. Returns `GroupSums` with point (P, V, L) and reps (P, R, V, L), where P is the
        strata then "pooled", V the values and L the total number of labels.
        """
        vals = [np.asarray(v, dtype=float) for v in values]
        for v in vals:
            if v.shape != (self.n_rows,):
                raise ValueError("every value must have one entry per row")
        sets = [(np.asarray(lab, dtype=np.int64), int(n)) for lab, n in label_sets]
        for lab, n in sets:
            if lab.shape != (self.n_rows,):
                raise ValueError("every label set must have one entry per row")
            if lab.max(initial=-1) >= n or lab.min(initial=0) < -1:
                raise ValueError("labels must lie in [-1, n_labels)")
        total = sum(n for _, n in sets)
        nv = len(vals)
        n_p = len(self.strata) + 1
        point = np.zeros((n_p, nv, total))
        reps = np.zeros((n_p, self.replicates, nv, total), dtype=np.float32)
        for i, s in enumerate(self.strata):
            rows, bidx, nb = self.rows[s], self.block_index[s], self.n_blocks[s]
            parts = []
            for lab, n in sets:
                ls = lab[rows]
                keep = ls >= 0
                key = bidx[keep] * n + ls[keep]
                parts.append(
                    np.stack(
                        [
                            np.bincount(key, weights=v[rows][keep], minlength=nb * n).reshape(nb, n)
                            for v in vals
                        ],
                        axis=1,
                    )
                )  # (nb, nv, n)
            X = np.concatenate(parts, axis=2).reshape(nb, nv * total)
            point[i] = X.sum(axis=0).reshape(nv, total)
            w = self.counts[s]
            for start in range(0, self.replicates, CHUNK):
                stop = min(start + CHUNK, self.replicates)
                reps[i, start:stop] = (w[start:stop].astype(np.float64) @ X).reshape(
                    stop - start, nv, total
                )
        point[-1] = point[:-1].sum(axis=0)
        reps[-1] = reps[:-1].sum(axis=0)
        return GroupSums(periods=self.periods, point=point, reps=reps)


@dataclass
class GroupSums:
    """Point and replicate sums: point (P, V, L), reps (P, R, V, L); P indexes `periods`."""

    periods: list[str]
    point: np.ndarray
    reps: np.ndarray

    def period_index(self, period: str) -> int:
        return self.periods.index(str(period))

    def total(self, period: str, value: int, cols: Sequence[int]) -> tuple[float, np.ndarray]:
        """Sum of one value over some label columns: the point sum and the (R,) replicate sums."""
        p = self.period_index(period)
        c = list(cols)
        block = self.reps[p][:, value][:, c].astype(np.float64)  # (R, len(c))
        return float(self.point[p, value, c].sum()), block.sum(axis=1)


@dataclass
class Stat:
    """A statistic's point estimate and its bootstrap replicates (NaN where undefined)."""

    point: float
    reps: np.ndarray

    def __sub__(self, other: Stat) -> Stat:
        return Stat(self.point - other.point, self.reps - other.reps)

    def __add__(self, other: Stat) -> Stat:
        return Stat(self.point + other.point, self.reps + other.reps)

    def scale(self, factor: float, offset: float = 0.0) -> Stat:
        return Stat(offset + factor * self.point, offset + factor * self.reps)


def ratio(num_point: float, num_reps: np.ndarray, den_point: float, den_reps: np.ndarray) -> Stat:
    """num / den, point and per replicate (NaN where the denominator is 0)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = float(num_point) / float(den_point) if den_point > 0 else float("nan")
        r = np.where(den_reps > 0, num_reps / np.where(den_reps > 0, den_reps, 1.0), np.nan)
    return Stat(p, np.asarray(r, dtype=float))


def percentile_ci(reps: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the replicates (NaN replicates ignored; NaN if all are NaN)."""
    r = np.asarray(reps, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan"), float("nan")
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(r, [tail, 100 - tail])
    return float(lo), float(hi)


def undefined_share(reps: np.ndarray) -> float:
    """Share of replicates where the statistic is undefined (an empty group)."""
    r = np.asarray(reps, dtype=float)
    return float(np.mean(~np.isfinite(r))) if len(r) else 0.0


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval for k successes in n trials (the naive cross-check of spec 7.3)."""
    if n <= 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Lower weighted median of `values` for each row of `weights` (r, n): the smallest value whose
    cumulative weight reaches half the total. NaN for a row with zero total weight."""
    v = np.asarray(values, dtype=float)
    w = np.atleast_2d(np.asarray(weights, dtype=float))
    order = np.argsort(v, kind="stable")
    vs = v[order]
    cum = np.cumsum(w[:, order], axis=1)
    total = cum[:, -1] if cum.shape[1] else np.zeros(len(w))
    out = np.full(len(w), np.nan)
    ok = total > 0
    if ok.any():
        idx = np.array(
            [
                np.searchsorted(c, 0.5 * t - 1e-9 * t)
                for c, t in zip(cum[ok], total[ok], strict=True)
            ]
        )
        out[ok] = vs[np.minimum(idx, len(vs) - 1)]
    return out
