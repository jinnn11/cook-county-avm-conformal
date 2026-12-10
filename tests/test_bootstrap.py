"""The paired block bootstrap (spec 11.3): the same seed gives the same draws, blocks are
resampled whole within each stratum, pooled sums add the strata, and pairing two methods on the
same draws gives a smaller standard error for their difference than independent draws do."""

from __future__ import annotations

import numpy as np
import pytest

from avmcp import bootstrap as B


def toy(n_blocks: int = 60, per_block: int = 8, strata: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(n_blocks), per_block)
    stratum = blocks % strata
    return rng, blocks, stratum


def test_same_seed_and_purpose_give_the_same_draws() -> None:
    _, blocks, stratum = toy()
    a = B.BlockBootstrap(stratum, blocks, 200, 7, "p")
    b = B.BlockBootstrap(stratum, blocks, 200, 7, "p")
    c = B.BlockBootstrap(stratum, blocks, 200, 7, "q")
    d = B.BlockBootstrap(stratum, blocks, 200, 8, "p")
    for s in a.strata:
        assert np.array_equal(a.counts[s], b.counts[s])
        assert not np.array_equal(a.counts[s], c.counts[s])
        assert not np.array_equal(a.counts[s], d.counts[s])
    v = np.arange(len(blocks), dtype=float)
    assert np.array_equal(
        a.sums([(np.zeros(len(v), int), 1)], [v]).reps,
        b.sums([(np.zeros(len(v), int), 1)], [v]).reps,
    )


def test_blocks_are_resampled_whole_within_their_stratum() -> None:
    _, blocks, stratum = toy()
    boot = B.BlockBootstrap(stratum, blocks, 100, 1, "whole")
    for s in boot.strata:
        # each replicate draws as many blocks as the stratum has
        assert (boot.counts[s].sum(axis=1) == boot.n_blocks[s]).all()
    for _, w in boot.row_weights(chunk=30):
        for b in np.unique(blocks):
            rows = blocks == b
            assert (w[:, rows] == w[:, rows][:, :1]).all()  # every row of a block shares its weight
        # a stratum's rows carry that stratum's total weight: no block moves between strata
        for s in boot.strata:
            per_rep = w[:, stratum == s].sum(axis=1)
            assert np.allclose(per_rep, (stratum == s).sum())


def test_point_sums_and_pooled_replicates_add_the_strata() -> None:
    rng, blocks, stratum = toy()
    v = rng.normal(size=len(blocks))
    labels = rng.integers(0, 3, size=len(blocks))
    labels[::7] = -1  # rows left out
    boot = B.BlockBootstrap(stratum, blocks, 50, 3, "sums")
    gs = boot.sums([(labels, 3)], [np.ones(len(v)), v])
    for i, s in enumerate(boot.strata):
        for lab in range(3):
            sel = (stratum == s) & (labels == lab)
            assert gs.point[i, 0, lab] == sel.sum()
            assert gs.point[i, 1, lab] == pytest.approx(v[sel].sum())
    assert np.allclose(gs.point[-1], gs.point[:-1].sum(axis=0))
    assert np.allclose(gs.reps[-1], gs.reps[:-1].sum(axis=0), atol=1e-4)
    # a replicate's sum equals the row-weighted sum
    start, w = next(boot.row_weights(chunk=5))
    sel = labels == 1
    assert np.allclose(gs.reps[-1, :5, 1, 1], (w[:, sel] * v[sel]).sum(axis=1), atol=1e-4)
    assert start == 0
    # GroupSums.total sums label columns
    pt, reps = gs.total("pooled", 1, [0, 2])
    assert pt == pytest.approx(v[(labels == 0) | (labels == 2)].sum())
    assert reps.shape == (50,)


def test_paired_difference_has_a_smaller_standard_error_than_unpaired() -> None:
    """Two methods whose misses share neighbourhood-month shocks: the difference of their coverage
    is far less variable on the same draws than on independent draws."""
    rng = np.random.default_rng(11)
    n_blocks, per = 400, 10
    blocks = np.repeat(np.arange(n_blocks), per)
    stratum = np.zeros(len(blocks), dtype=int)
    shock = rng.normal(0, 1.0, n_blocks)[blocks]
    noise = rng.normal(0, 0.3, len(blocks))
    cov_a = (shock + noise < 1.3).astype(float)
    cov_b = (shock + noise < 1.5).astype(float)
    lab = [(np.zeros(len(blocks), dtype=int), 1)]
    boot1 = B.BlockBootstrap(stratum, blocks, 500, 5, "one")
    boot2 = B.BlockBootstrap(stratum, blocks, 500, 5, "two")
    a1 = boot1.sums(lab, [np.ones(len(blocks)), cov_a]).reps[-1, :, :, 0]
    b1 = boot1.sums(lab, [np.ones(len(blocks)), cov_b]).reps[-1, :, :, 0]
    b2 = boot2.sums(lab, [np.ones(len(blocks)), cov_b]).reps[-1, :, :, 0]
    ra, rb1, rb2 = a1[:, 1] / a1[:, 0], b1[:, 1] / b1[:, 0], b2[:, 1] / b2[:, 0]
    assert np.std(rb1 - ra) < 0.5 * np.std(rb2 - ra)


def test_block_ci_is_wider_than_the_naive_one_under_block_correlation() -> None:
    rng = np.random.default_rng(2)
    n_blocks, per = 300, 20
    blocks = np.repeat(np.arange(n_blocks), per)
    p_block = np.clip(rng.normal(0.8, 0.15, n_blocks), 0, 1)[blocks]
    cov = (rng.uniform(size=len(blocks)) < p_block).astype(float)
    boot = B.BlockBootstrap(np.zeros(len(blocks), int), blocks, 1000, 9, "cp")
    gs = boot.sums([(np.zeros(len(blocks), int), 1)], [np.ones(len(blocks)), cov])
    st = B.ratio(gs.point[-1, 1, 0], gs.reps[-1, :, 1, 0], gs.point[-1, 0, 0], gs.reps[-1, :, 0, 0])
    lo, hi = B.percentile_ci(st.reps)
    clo, chi = B.clopper_pearson(int(cov.sum()), len(cov))
    assert lo < st.point < hi
    assert (hi - lo) > 1.5 * (chi - clo)


def test_ratio_and_percentile_helpers() -> None:
    st = B.ratio(3.0, np.array([1.0, 2.0, 0.0]), 4.0, np.array([2.0, 4.0, 0.0]))
    assert st.point == 0.75
    assert np.isnan(st.reps[2]) and st.reps[0] == 0.5
    assert B.undefined_share(st.reps) == pytest.approx(1 / 3)
    lo, hi = B.percentile_ci(np.arange(101, dtype=float))
    assert (lo, hi) == pytest.approx((2.5, 97.5))
    assert np.isnan(B.percentile_ci(np.array([np.nan]))[0])
    d = (st - st.scale(2.0)).scale(-1.0, 0.0)
    assert d.point == pytest.approx(0.75)


def test_clopper_pearson_matches_scipy() -> None:
    from scipy import stats

    for k, n in ((0, 10), (3, 10), (10, 10), (873, 1000)):
        ref = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
        assert B.clopper_pearson(k, n) == pytest.approx((ref.low, ref.high))


def test_weighted_median_matches_brute_force() -> None:
    rng = np.random.default_rng(4)
    v = rng.normal(size=51)
    assert B.weighted_median(v, np.ones((1, 51)))[0] == np.median(v)
    w = rng.integers(0, 4, size=(20, 51)).astype(float)
    got = B.weighted_median(v, w)
    for r in range(20):
        expanded = np.repeat(v, w[r].astype(int))
        lower = np.sort(expanded)[(len(expanded) - 1) // 2]
        assert got[r] == lower
    assert np.isnan(B.weighted_median(v, np.zeros((1, 51)))[0])


def test_bad_inputs_are_refused() -> None:
    _, blocks, stratum = toy()
    with pytest.raises(ValueError):
        B.BlockBootstrap(stratum[:-1], blocks, 10, 1, "x")
    boot = B.BlockBootstrap(stratum, blocks, 10, 1, "x")
    with pytest.raises(ValueError):
        boot.sums([(np.full(len(blocks), 5), 3)], [np.ones(len(blocks))])
    with pytest.raises(ValueError):
        boot.sums([(np.zeros(len(blocks), int), 1)], [np.ones(3)])
