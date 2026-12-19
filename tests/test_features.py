"""Column whitelist and its leakage guards (PREREGISTRATION.md section 2.5: no excluded column,
no `acs5_*` column outside R11)."""

from __future__ import annotations

from pathlib import Path

import pytest

from avmcp import features as F
from avmcp.config import DATA_DIR

MODEL_DIR = DATA_DIR / "models"
PRED_DIR = DATA_DIR / "predictions"
NON_TEXT_MODEL_SUFFIXES = {".pkl", ".pickle", ".joblib", ".bin", ".lgb", ".model"}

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
    assert set(F.spec()["required_categoricals"]) <= set(cats)
    assert cats == F.categorical_features(s25)
    assert len(cats) + len(F.numeric_features(s26)) == 113


def _saved_model_feature_names() -> list[tuple[Path, list[str]]]:
    """feature_names from LightGBM text models saved under data/models (none before the point models are fitted)."""
    out = []
    for path in sorted(MODEL_DIR.glob("**/*.txt")):
        with open(path) as f:
            for line in f:
                if line.startswith("feature_names="):
                    out.append((path, line.strip().split("=", 1)[1].split(" ")))
                    break
            else:
                raise AssertionError(f"{path} is not a LightGBM text model (no feature_names line)")
    return out


def test_saved_models_use_only_whitelisted_columns() -> None:
    """Every saved model is LightGBM text under data/models and uses only whitelisted
    inputs; R11 models may add acs5_* columns and R9 models a derived (non-upstream) column."""
    other = sorted(p for p in MODEL_DIR.rglob("*") if p.suffix in NON_TEXT_MODEL_SUFFIXES)
    assert not other, f"save models as LightGBM text (.txt) under data/models: {other[:3]}"
    models = _saved_model_feature_names()
    if not models:
        # "The point models ran here" is judged by a git-ignored output of the same run, not by
        # the tracked results/point_metrics.json, which a fresh clone (and CI) has without data/.
        predictions = sorted(PRED_DIR.glob("origin_*.parquet"))
        assert not predictions, (
            "data/predictions holds model predictions, so the point models ran on this machine, "
            "but data/models holds no LightGBM text model to check"
        )
        pytest.skip("no saved models here (a fresh clone or CI: data/ is git-ignored)")
    upstream = {n for y in (2025, 2026) for n, _ in F.load_upstream_schema(y)}
    for path, names in models:
        where = path.relative_to(MODEL_DIR).as_posix().lower()
        extra = tuple(F.acs_columns()) if "r11" in where else ()
        if "r9" in where:
            extra += tuple(n for n in names if n not in upstream)
        F.check_model_features(names, extra_allowed=extra)


def test_check_model_features() -> None:
    F.check_model_features(F.feature_columns())
    F.check_model_features(F.spec()["basic_model"])
    for bad in (["meta_cdu"], ["acs5_median_income_household_past_year"], ["sv_is_outlier"]):
        with pytest.raises(ValueError, match="outside the whitelist"):
            F.check_model_features(F.feature_columns() + bad)
    acs = tuple(F.acs_columns())
    F.check_model_features(F.feature_columns() + list(acs), extra_allowed=acs)
    F.check_model_features(["char_yrblt", "ihs_index_lag1"], extra_allowed=("ihs_index_lag1",))
    with pytest.raises(ValueError, match="cannot be allowed"):
        F.check_model_features(["meta_cdu"], extra_allowed=("meta_cdu",))


def test_basic_model_features_are_whitelisted() -> None:
    basic = F.spec()["basic_model"]
    assert len(basic) == 25 == len(set(basic))
    assert set(basic) <= set(F.feature_columns())
