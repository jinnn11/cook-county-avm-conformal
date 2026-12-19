"""The algorithmic validation flag (DATA.md section 5; PREREGISTRATION.md section 2.5).

Fast tests use small synthetic frames; tests marked slow check the pinned files.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from avmcp import data as D


def _frame(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(D.REASON_COLS)).astype("string")


def test_algorithmic_flag_needs_a_price_reason(cfg: dict) -> None:
    df = _frame(
        [
            ("Low price", None, None),
            ("Non-person sale", "High price per square foot", None),
            ("Non-person sale", "Statistical Anomaly", "PTAX-203 Exclusion"),
            (None, None, None),
            ("Short-term owner", None, "Raw price threshold"),
        ]
    )
    flag = D.algorithmic_flag(df, cfg["validation_flag"]["price_reasons"])
    assert flag.tolist() == [True, True, False, False, True]


def test_flag_type_groups(cfg: dict) -> None:
    df = _frame(
        [
            ("Low price", None, None),  # (a) price only
            ("Low price", "Family Sale", "Non-person sale"),  # (b) non-market wins over (c)
            ("High price", "Statistical Anomaly", None),  # (c)
            ("Non-person sale", None, None),  # not flagged
            ("Price swing / Home flip", "Low price per square foot", None),  # (b)
        ]
    )
    got = D.flag_type(df, cfg["validation_flag"]).astype(str).tolist()
    assert got == [
        "a_price_only",
        "b_price_nonmarket",
        "c_price_supplementary",
        "valid",
        "b_price_nonmarket",
    ]


def test_unknown_reason_is_rejected(cfg: dict) -> None:
    df = _frame([("Low price", "Some new reason", None)])
    with pytest.raises(ValueError, match="unclassified"):
        D.check_known_reasons(df, cfg["validation_flag"])


def test_review_parsing() -> None:
    js = pd.Series(
        [
            None,
            json.dumps(
                {
                    "is_arms_length": False,
                    "is_flip": True,
                    "has_characteristic_change": "no",
                    "has_class_change": False,
                }
            ),
        ],
        dtype="string",
    )
    out = D.parse_review(js, 2)
    assert out["sv_has_review"].tolist() == [False, True]
    assert out["sv_review_is_flip"].isna().iloc[0] and bool(out["sv_review_is_flip"].iloc[1])
    assert out["sv_review_characteristic_change"].iloc[1] == "no"
    lab = D.final_review_label(
        pd.Series(
            ["Review: Non-Arms-Length, Algorithm: Low price", "Algorithm: Valid Sale", None],
            dtype="string",
        )
    )
    assert lab.iloc[0] == "Non-Arms-Length"
    assert lab.iloc[1:].isna().all()


def _reviewed(rows: list[tuple]) -> pd.DataFrame:
    """(algorithm flag, is_arms_length, is_flip, characteristic change, class change) per row;
    None as is_arms_length means no review."""
    has = [r[1] is not None for r in rows]
    return pd.DataFrame(
        {
            "sv_has_review": has,
            "sv_algo_outlier": [r[0] for r in rows],
            "sv_review_is_arms_length": pd.array([r[1] for r in rows], dtype="boolean"),
            "sv_review_is_flip": pd.array([r[2] for r in rows], dtype="boolean"),
            "sv_review_characteristic_change": pd.array([r[3] for r in rows], dtype="string"),
            "sv_review_has_class_change": pd.array([r[4] for r in rows], dtype="boolean"),
        }
    )


def test_final_label_rule_is_asymmetric() -> None:
    df = _reviewed(
        [
            (False, False, False, "no", False),  # kept by the algorithm, not arm's-length
            (False, True, True, "no", False),  # kept, flip
            (False, True, False, "yes_major", False),  # kept, major change
            (False, True, False, "no", True),  # kept, class change
            (True, False, False, "no", False),  # flagged, not arm's-length
            (True, False, True, "yes_minor", False),  # flagged, flip wins over non-arm's-length
            (True, True, False, "yes_minor", False),  # flagged, cleared by the analyst
            (True, True, False, "yes_major", False),  # flagged, major change
            (True, None, None, None, None),  # no review
        ]
    )
    got = D.final_label_rule(df)
    assert got.iloc[:8].tolist() == [
        "Valid Sale",
        "Valid Sale",
        "Major Characteristic Change",
        "Major Characteristic Change",
        "Non-Arms-Length",
        "Flip",
        "Valid Sale",
        "Major Characteristic Change",
    ]
    assert pd.isna(got.iloc[8])
    g = D.analyst_review_groups(df)
    assert g["not_arms_length"].tolist() == [1, 0, 0, 0, 1, 1, 0, 0, 0]
    assert g["flip"].tolist() == [0, 1, 0, 0, 0, 1, 0, 0, 0]
    assert g["analyst_valid"].tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 0]
    assert not g.iloc[8].any()


@pytest.mark.slow
@pytest.mark.parametrize("which", ["raw2026", "raw2025"])
def test_flag_reproduces_sv_is_outlier_without_review(
    which: str, request: pytest.FixtureRequest
) -> None:
    df = request.getfixturevalue(which)
    unreviewed = ~df["sv_has_review"].to_numpy(dtype=bool)
    algo = df["sv_algo_outlier"].to_numpy(dtype=bool)
    final = df["sv_is_outlier"].astype(bool).to_numpy()
    assert (algo[unreviewed] != final[unreviewed]).sum() == 0
    if which == "raw2026":
        assert int((~algo & unreviewed).sum()) == 375_337
        assert int((algo & unreviewed).sum()) == 23_590


@pytest.mark.slow
def test_review_labels_only_in_2025(raw2026: pd.DataFrame, raw2025: pd.DataFrame) -> None:
    years = set(raw2026.loc[raw2026["sv_has_review"], "sale_year"])
    assert years == {2025}
    has_review_prefix = (
        raw2026["sv_outlier_reason"].astype("string").str.startswith("Review:").fillna(False)
    )
    assert (has_review_prefix.to_numpy() == raw2026["sv_has_review"].to_numpy()).all()
    assert not raw2025["sv_has_review"].any()


@pytest.mark.slow
def test_flag_share_by_year(sample2026: pd.DataFrame) -> None:
    share = sample2026.groupby("sale_year")["sv_algo_outlier"].mean()
    assert np.all((share >= 0.056) & (share <= 0.066)), share.round(4).to_dict()
