"""Interval score, relative width, miss directions and group aggregation (spec 11.3)."""

from __future__ import annotations

import numpy as np
import pytest

from avmcp import metrics as M


def test_interval_score_and_miss_direction() -> None:
    y = np.array([0.0, 2.0, -1.0])
    lo, hi = np.array([-1.0, -1.0, 0.0]), np.array([1.0, 1.0, 1.0])
    r = M.interval_rows(y, lo, hi, np.zeros(3), 0.10)
    # inside: width 2; above by 1: 2 + 20 x 1; below by 1: 1 + 20 x 1
    assert r["interval_score"].tolist() == [2.0, 22.0, 21.0]
    assert r["covered"].tolist() == [True, False, False]
    assert r["above"].tolist() == [False, True, False]
    assert r["below"].tolist() == [False, False, True]
    # bounds are inclusive
    edge = M.interval_rows(np.array([1.0, -1.0]), np.full(2, -1.0), np.ones(2), np.zeros(2), 0.1)
    assert edge["covered"].all()
    with pytest.raises(ValueError):
        M.interval_rows(y, hi, lo, np.zeros(3), 0.10)


def test_relative_dollar_width() -> None:
    r = M.interval_rows(
        np.array([np.log(100.0)]), np.log([90.0]), np.log([110.0]), np.log([100.0]), 0.1
    )
    assert r["rel_width"][0] == pytest.approx(0.20)
    assert r["log_width"][0] == pytest.approx(np.log(110 / 90))


def test_group_aggregation_and_worst_group() -> None:
    y = np.array([0.0, 0.0, 5.0, 0.0, 5.0, 5.0])
    lo, hi = np.full(6, -1.0), np.full(6, 1.0)
    groups = np.array([0, 0, 0, 1, 1, 2])
    r = M.interval_rows(y, lo, hi, np.zeros(6), 0.1)
    out = M.by_group(r, groups, [0, 1, 2])
    assert [g["n"] for g in out] == [3, 2, 1]
    assert [g["coverage"] for g in out] == pytest.approx([2 / 3, 1 / 2, 0.0])
    assert M.summarize(r)["coverage"] == pytest.approx(0.5)
    assert M.summarize(r, groups == 2)["above"] == 1.0
    assert M.summarize(r, np.zeros(6, dtype=bool)) == {"n": 0}
    # the minimum group size keeps the one-sale group out of the worst-group statistic
    assert M.worst_group(out, min_n=2)["group"] == 1
    assert M.worst_group(out, min_n=1)["group"] == 2
    assert M.worst_group(out, min_n=10) is None
    masked = M.by_group(r, groups, [0, 1], mask=np.array([1, 0, 1, 1, 1, 1], dtype=bool))
    assert [g["n"] for g in masked] == [2, 2]
