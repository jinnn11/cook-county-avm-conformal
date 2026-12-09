"""Salt-independent split keys (docs/decisions.md 29). Day 2 adds the arm A/B window checks.

Fast tests use synthetic IDs; the slow test in tests/test_contract.py checks the fetched files.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from avmcp import data as D
from avmcp import splits as S

KEY = "cook-county-avm-conformal/split-key/v1"
BITS = 14
# Synthetic parcel numbers, built at run time (no PIN-shaped literal in the repo).
PINS = ["17031" + "01010" + "0000", "9" * 14, "1" * 14]


def test_config_matches_the_pinned_key(cfg: dict) -> None:
    assert cfg["splits"] == {"key": KEY, "bucket_bits": BITS}


def test_id_buckets_are_fixed_and_salt_free() -> None:
    # Golden values: a change to the key, the hash or the bit layout changes every split.
    assert D.id_buckets(PINS, KEY, "pin", BITS).tolist() == [15500, 14454, 3985]
    assert D.id_buckets(PINS, KEY, "doc", BITS).tolist() == [11726, 892, 15177]
    # whitespace is stripped, missing stays missing
    out = D.id_buckets([PINS[0] + " ", None], KEY, "pin", BITS)
    assert out.iloc[0] == 15500 and pd.isna(out.iloc[1])


def test_salted_ids_change_with_the_salt_but_buckets_do_not() -> None:
    a = D.salted_ids(PINS, b"a" * 32, "pin")
    b = D.salted_ids(PINS, b"b" * 32, "pin")
    assert (a != b).all()
    assert D.id_buckets(PINS, KEY, "pin", BITS).equals(D.id_buckets(PINS, KEY, "pin", BITS))


def test_split_share_grouping_and_independence() -> None:
    buckets = np.arange(2**BITS)
    cal = S.in_split(buckets, 0.20, 20261209, "arm_a_calibration", BITS)
    es = S.in_split(buckets, 0.10, 20261209, "arm_a_early_stopping", BITS)
    assert abs(cal.mean() - 0.20) < 0.01
    assert abs(es.mean() - 0.10) < 0.01
    # different purposes are (close to) independent
    assert abs((cal & es).mean() - 0.02) < 0.005
    # same seed and purpose: same split; another seed: another split
    assert (S.in_split(buckets, 0.20, 20261209, "arm_a_calibration", BITS) == cal).all()
    assert (S.in_split(buckets, 0.20, 1, "arm_a_calibration", BITS) != cal).any()
    # rows of one bucket (one home's sales) always land on the same side
    rows = np.array([5, 5, 5, 77, 77])
    side = S.in_split(rows, 0.5, 20261209, "any", BITS)
    assert side[0] == side[1] == side[2] and side[3] == side[4]


def test_split_rejects_missing_or_out_of_range_buckets() -> None:
    with pytest.raises(ValueError, match="missing"):
        S.in_split(pd.array([1, None], dtype="Int32"), 0.2, 1, "x", BITS)
    with pytest.raises(ValueError, match="outside"):
        S.in_split(np.array([2**BITS]), 0.2, 1, "x", BITS)
    with pytest.raises(ValueError, match="outside"):
        S.in_split(np.array([-1]), 0.2, 1, "x", BITS)


def _frame(salt: bytes) -> pd.DataFrame:
    pins = [PINS[0], PINS[1], PINS[0], PINS[2]]
    docs = ["d1", "d2", "d3", "d4"]
    return pd.DataFrame(
        {
            "pin_id": D.salted_ids(pins, salt, "pin"),
            "doc_id": D.salted_ids(docs, salt, "doc"),
            "pin_bucket": D.id_buckets(pins, KEY, "pin", BITS),
            "meta_sale_price": [100_000.0, 250_000.0, 120_000.0, 90_000.0],
            "meta_class": pd.Categorical(["203", "211", "203", "202"]),
        }
    )


def test_content_fingerprint_ignores_the_salt_but_not_the_content() -> None:
    a, b = _frame(b"a" * 32), _frame(b"b" * 32)
    assert not a["pin_id"].equals(b["pin_id"])
    assert D.content_fingerprint(a) == D.content_fingerprint(b)
    changed = a.copy()
    changed.loc[3, "meta_sale_price"] = 91_000.0
    assert D.content_fingerprint(changed) != D.content_fingerprint(a)
    regrouped = a.copy()  # the fourth sale now belongs to the first home
    regrouped.loc[3, "pin_id"] = a.loc[0, "pin_id"]
    assert D.content_fingerprint(regrouped) != D.content_fingerprint(a)
