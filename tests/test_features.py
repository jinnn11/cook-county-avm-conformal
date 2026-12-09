"""Column whitelist (spec 3.5) and leakage guards 3 and 5 (spec 5.3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from avmcp import features as F
from avmcp.config import DATA_DIR

LEAKY_PREFIXES = (
    "acs5_",
    "sv_",
    "meta_mailed_",
    "meta_certified_",
    "meta_board_",
    "meta_1yr_pri_board_",
    "meta_2yr_pri_board_",
)
LEAKY_NAMES = {
    "char_recent_renovation",
    "meta_cdu",
    "other_ihs_avg_year_index",
    "other_tax_bill_amount_total",
    "other_tax_bill_rate",
}


@pytest.mark.parametrize(("year", "n_excluded"), [(2026, 88), (2025, 86)])
def test_every_upstream_column_classified_once(year: int, n_excluded: int) -> None:
    upstream = [n for n, _ in F.load_upstream_schema(year)]
    res = F.classify(upstream)
    assert res.unclassified == []
    assert res.duplicated == []
    assert res.counts == {
        "upstream": len(upstream),
        "features": 113,
        "target_and_date": 2,
        "excluded": n_excluded,
    }
    assert len(upstream) == 113 + 2 + n_excluded


def test_whitelist_counts_and_no_overlap() -> None:
    feats = F.feature_columns()
    assert len(feats) == 113 == len(set(feats))
    assert not set(feats) & set(F.excluded_flat())
    assert len(F.excluded_flat()) == 88 == len(set(F.excluded_flat()))


def test_no_leaky_column_is_a_feature() -> None:
    feats = set(F.feature_columns())
    assert not {c for c in feats if c.startswith(LEAKY_PREFIXES)}
    assert not feats & LEAKY_NAMES
    assert not feats & set(F.never_read())
    assert {"meta_sale_price", "meta_sale_date"}.isdisjoint(feats)


def test_unknown_column_fails_classification() -> None:
    upstream = [n for n, _ in F.load_upstream_schema(2026)] + ["char_new_upstream_column"]
    assert F.classify(upstream).unclassified == ["char_new_upstream_column"]


@pytest.mark.parametrize("year", [2025, 2026])
def test_read_set_never_requests_personal_columns(year: int) -> None:
    upstream = [n for n, _ in F.load_upstream_schema(year)]
    cols = F.columns_to_read(upstream)
    assert not set(cols) & set(F.never_read())
    assert set(F.feature_columns()) <= set(cols)
    assert {"meta_pin", "meta_sale_document_num"} <= set(cols)  # hashed at once by 01_fetch.py


def test_categoricals_follow_upstream_types() -> None:
    s26 = F.load_upstream_schema(2026)
    s25 = F.load_upstream_schema(2025)
    cats = F.categorical_features(s26)
    assert set(F.spec()["spec_named_categoricals"]) <= set(cats)
    assert cats == F.categorical_features(s25)
    assert len(cats) + len(F.numeric_features(s26)) == 113


def _saved_model_feature_names() -> list[tuple[Path, list[str]]]:
    """feature_names from LightGBM text models saved under data/models (none before Day 2)."""
    out = []
    for path in sorted((DATA_DIR / "models").glob("**/*.txt")):
        with open(path) as f:
            for line in f:
                if line.startswith("feature_names="):
                    out.append((path, line.strip().split("=", 1)[1].split(" ")))
                    break
    return out


def test_saved_models_use_no_excluded_column() -> None:
    models = _saved_model_feature_names()
    if not models:
        pytest.skip("no saved models yet")
    excluded = set(F.excluded_flat())
    for path, names in models:
        robustness_acs = "r11" in path.as_posix().lower()
        bad = {n for n in names if n in excluded and not (robustness_acs and n.startswith("acs5_"))}
        assert not bad, (path, sorted(bad))


def test_basic_model_features_are_whitelisted() -> None:
    basic = F.spec()["basic_model"]
    assert len(basic) == 25 == len(set(basic))
    assert set(basic) <= set(F.feature_columns())
