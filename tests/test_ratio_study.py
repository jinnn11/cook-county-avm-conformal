"""Ratio-study statistics against hand-computed values (spec 11.3).

During development the module was also checked against the worked example in the IAAO 2026
standard (its Table 10.2: COD 24.65, PRD 0.993, PRB 0.1871 with 90% interval 0.0864 to 0.2878, VEI
48.53% with 90% interval 29.52% to 67.54%), and it reproduced every one of those values. The example
data are not copied here because the standard is a copyrighted document (docs/decisions.md).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from avmcp import ratio_study as R


def three_sales() -> tuple[np.ndarray, np.ndarray, list[Fraction], list[Fraction]]:
    """Ratios 1.1, 1.0 and 0.9 (median 1), with sale prices chosen so the value proxies
    0.5 x sale + 0.5 x predicted / median ratio = sale x (1 + ratio) / 2 are 100, 200 and 400."""
    ratios = [Fraction(11, 10), Fraction(1), Fraction(9, 10)]
    proxies = [Fraction(100), Fraction(200), Fraction(400)]
    sale = [p * 2 / (1 + r) for p, r in zip(proxies, ratios, strict=True)]
    pred = [r * s for r, s in zip(ratios, sale, strict=True)]
    return np.array([float(x) for x in pred]), np.array([float(x) for x in sale]), pred, sale


def test_cod_prd_prb_on_a_hand_computed_example() -> None:
    pred, sale, pred_q, sale_q = three_sales()
    # COD: median ratio 1; absolute deviations 0.1, 0, 0.1; mean 1/15; x 100 / 1
    assert R.cod(pred, sale) == pytest.approx(100 / 15)
    # PRD: the mean ratio is 1, so PRD = sum(sale) / sum(pred), here an exact fraction
    assert R.prd(pred, sale) == pytest.approx(float(sum(sale_q) / sum(pred_q)))
    # PRB: y = ratio - 1 = 0.1, 0, -0.1 against log2(proxy) = c, c + 1, c + 2: slope exactly -0.1
    out = R.prb(pred, sale)
    assert out["prb"] == pytest.approx(-0.1)
    assert out["se"] == pytest.approx(0.0, abs=1e-12)  # a perfect line
    np.testing.assert_allclose(R.value_proxy(pred, sale), [100, 200, 400])


def test_cod_by_definition_on_four_sales() -> None:
    sale = np.array([100.0, 200.0, 300.0, 400.0])
    pred = np.array([120.0, 200.0, 270.0, 320.0])  # ratios 1.2, 1.0, 0.9, 0.8; median 0.95
    # mean |r - 0.95| = (0.25 + 0.05 + 0.05 + 0.15) / 4 = 0.125
    assert R.cod(pred, sale) == pytest.approx(100 * 0.125 / 0.95)
    # mean ratio 0.975; total predicted / total sale = 910 / 1000
    assert R.prd(pred, sale) == pytest.approx(0.975 / 0.91)


def test_proportional_values_are_perfectly_uniform() -> None:
    sale = np.linspace(100_000, 900_000, 40)
    rs = R.ratio_study(0.9 * sale, sale)
    assert rs["median_ratio"] == pytest.approx(0.9)
    assert rs["cod"] == pytest.approx(0.0, abs=1e-9)
    assert rs["prd"] == pytest.approx(1.0)
    assert rs["prb"] == pytest.approx(0.0, abs=1e-12)
    assert rs["vei"] == pytest.approx(0.0, abs=1e-9)
    assert all(rs["meets"].values())


def test_flat_values_are_regressive() -> None:
    sale = np.linspace(100_000, 600_000, 60)
    rs = R.ratio_study(np.full(60, 300_000.0), sale)
    assert rs["prd"] > 1.03
    assert rs["prb"] < -0.05
    assert rs["vei"] < -10
    assert rs["vei_outcome"].startswith("regressive")
    assert not rs["meets"]["prb"] and not rs["meets"]["vei"]


def test_vei_group_sizes_follow_type_7_positions() -> None:
    assert [R.vei_group_count(n) for n in (19, 20, 50, 51, 500, 501)] == [None, 2, 2, 4, 4, 10]
    # the standard's quartile example: 54 ratios split 14, 13, 13, 14 under type-7 positions
    assert np.bincount(R.quantile_groups(54, 4)).tolist() == [14, 13, 13, 14]
    assert np.bincount(R.quantile_groups(20, 2)).tolist() == [10, 10]
    counts = np.bincount(R.quantile_groups(501, 10))
    assert counts.tolist() == [51] + [50] * 9


def test_vei_compares_first_and_last_groups() -> None:
    # 10 cheap homes at ratio 0.8 and 10 dear homes at 1.2: median ratio 1, VEI = 100 x 0.4 / 1
    sale = np.r_[np.arange(100.0, 110.0), np.arange(200.0, 210.0)]
    ratio = np.r_[np.full(10, 0.8), np.full(10, 1.2)]
    out = R.vei(ratio * sale, sale)
    assert out["groups"] == 2
    assert out["vei"] == pytest.approx(40.0)
    assert out["ci_low"] == pytest.approx(40.0) and out["ci_high"] == pytest.approx(40.0)
    assert out["outcome"] == "progressive (not acceptable)"


def test_vei_outcomes() -> None:
    assert R.vei_outcome(5.0, -1.0, 11.0) == "acceptable"
    assert R.vei_outcome(-15.0, -20.0, -9.0) == "acceptable (interval overlaps the range)"
    assert R.vei_outcome(-15.0, -20.0, -11.0) == "regressive (not acceptable)"
    assert R.vei_outcome(15.0, 11.0, 20.0) == "progressive (not acceptable)"


def test_inputs_are_checked() -> None:
    with pytest.raises(ValueError):
        R.cod([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        R.cod([1.0, -2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        R.prd([], [])
    assert R.vei(np.ones(10), np.ones(10))["outcome"] == "too few sales"
