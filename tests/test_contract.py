"""Data contract for the pinned CCAO files (spec sections 3.1 and 3.3). Needs `make data`.

Expected values are typed in from the spec, which re-checked them against the file on
2026-12-09; they are not read back from results/, so this is an independent check.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from avmcp import data as D
from avmcp import features as F
from avmcp.config import RESULTS_DIR

pytestmark = pytest.mark.slow

# sale year: (rows, % flagged by sv_is_outlier to 1 decimal, median price), before filters
RAW_2026 = {
    2017: (48_840, 6.2, 234_000),
    2018: (49_252, 6.3, 239_000),
    2019: (47_452, 6.4, 249_000),
    2020: (48_797, 5.6, 275_000),
    2021: (50_368, 5.8, 310_000),
    2022: (47_373, 6.5, 319_300),
    2023: (38_566, 6.2, 320_000),
    2024: (36_627, 5.7, 350_000),
    2025: (37_920, 6.8, 370_000),
}
# sale year: (filtered sales, validated by the algorithmic flag, validated by the final flag)
FILTERED_2026 = {
    2017: (47_533, 44_517, 44_517),
    2018: (48_358, 45_262, 45_262),
    2019: (46_526, 43_521, 43_521),
    2020: (47_945, 45_241, 45_241),
    2021: (49_497, 46_579, 46_579),
    2022: (46_519, 43_460, 43_460),
    2023: (37_834, 35_444, 35_444),
    2024: (36_019, 33_957, 33_957),
    2025: (36_953, 34_798, 34_399),
}
TEST_YEARS = [2021, 2022, 2023, 2024, 2025]


def test_raw_shape_and_ranges(raw2026: pd.DataFrame) -> None:
    assert len(raw2026) == 405_195
    assert raw2026["meta_sale_date"].min() == pd.Timestamp("2017-01-01")
    assert raw2026["meta_sale_date"].max() == pd.Timestamp("2025-12-31")
    assert raw2026["meta_township_code"].nunique() == 38
    assert raw2026["meta_nbhd_code"].nunique() == 848
    assert (pd.to_numeric(raw2026["meta_year"]) == raw2026["sale_year"]).all()


def test_raw_by_year(raw2026: pd.DataFrame) -> None:
    for year, (rows, pct, median) in RAW_2026.items():
        g = raw2026[raw2026["sale_year"] == year]
        assert len(g) == rows, year
        assert round(100 * g["sv_is_outlier"].astype(bool).mean(), 1) == pct, year
        assert float(np.median(g["meta_sale_price"])) == median, year


def test_classes_and_prices(raw2026: pd.DataFrame) -> None:
    counts = raw2026["meta_class"].astype(str).value_counts()
    expected = {"202", "203", "204", "205", "206", "207", "208", "209", "210", "211", "212"}
    expected |= {"234", "278", "295", "218", "219"}
    assert set(counts.index) == expected
    assert counts["218"] == 7 and counts["219"] == 1
    small = raw2026[raw2026["meta_class"].astype(str).isin(["218", "219"])]
    assert set(small["meta_modeling_group"].astype(str)) == {"BB"}
    price = raw2026["meta_sale_price"].to_numpy(dtype=float)
    assert price.min() == 10_001
    assert np.percentile(price, 1) == 25_100
    assert np.percentile(price, 50) == 290_000
    assert np.percentile(price, 99) == 1_865_000


def test_cards_documents_proration(raw2026: pd.DataFrame) -> None:
    mc = raw2026["ind_pin_is_multicard"].astype("boolean")
    mc_true = mc.fillna(False).to_numpy(dtype=bool)
    assert mc_true.sum() == 7_245
    assert mc.isna().sum() == 3
    assert raw2026.loc[mc_true, "doc_id"].nunique() == 2_985
    assert raw2026["doc_id"].notna().all()
    assert raw2026["doc_id"].nunique() == 400_935
    dup = raw2026["doc_id"].duplicated(keep=False).to_numpy()
    assert not (dup & ~mc_true).any(), "duplicate document numbers outside multi-card rows"
    assert raw2026["ind_pin_is_prorated"].astype("boolean").fillna(False).sum() == 812


def test_acs_vintage(raw2026: pd.DataFrame) -> None:
    acs = pd.to_numeric(raw2026["loc_census_acs5_data_year"], errors="coerce")
    offset = acs - raw2026["sale_year"]
    assert (offset == 0).sum() == 330_642
    assert set(offset[raw2026["sale_year"] <= 2023].dropna()) == {0}
    assert set(offset[raw2026["sale_year"] == 2024].dropna()) == {-1}
    assert set(offset[raw2026["sale_year"] == 2025].dropna()) == {-2}


def test_review_regime_2025(raw2026: pd.DataFrame, sample2026: pd.DataFrame) -> None:
    rv = raw2026[raw2026["sv_has_review"]]
    assert len(rv) == 6_268
    assert set(rv["sale_year"]) == {2025}
    assert rv["meta_sale_date"].min() >= pd.Timestamp("2025-01-01")
    assert rv["meta_sale_date"].max() <= pd.Timestamp("2025-10-31")
    assert round(100 * len(rv) / (raw2026["sale_year"] == 2025).sum(), 1) == 16.5
    assert rv["sv_outlier_reason"].astype(str).str.startswith("Review:").all()
    # after the filters (spec 3.3): 188 of 907 algorithm-flagged sales carry the final label
    # 'Valid Sale', and 587 algorithm-valid sales carry an outlier label
    s = sample2026[sample2026["sv_has_review"]]
    algo = s["sv_algo_outlier"].astype(bool)
    final = s["sv_is_outlier"].astype(bool)
    assert algo.sum() == 907
    assert (algo & ~final).sum() == 188
    assert (~algo & final).sum() == 587


def test_review_answers_and_final_label_rule(
    raw2026: pd.DataFrame, sample2026: pd.DataFrame
) -> None:
    """The final review label is the CCAO's asymmetric rule, not the analyst's answers (DATA.md 6)."""
    for df in (raw2026, sample2026):
        rv = df[df["sv_has_review"]]
        label = D.final_review_label(rv["sv_outlier_reason"])
        assert (D.final_label_rule(rv) == label).all()
        assert (rv["sv_is_outlier"].astype(bool) == (label != "Valid Sale")).all()
    rv = raw2026[raw2026["sv_has_review"]]
    label = D.final_review_label(rv["sv_outlier_reason"])
    algo = rv["sv_algo_outlier"].astype(bool)
    # 'Non-Arms-Length' and 'Flip' labels occur only where the algorithm flagged the price
    assert ((label == "Non-Arms-Length") & algo).sum() == (label == "Non-Arms-Length").sum() == 508
    assert ((label == "Flip") & algo).sum() == (label == "Flip").sum() == 59

    s = sample2026[sample2026["sv_has_review"]]
    g = D.analyst_review_groups(s)
    algo = s["sv_algo_outlier"].astype(bool).to_numpy()
    final = s["sv_is_outlier"].astype(bool).to_numpy()
    label = D.final_review_label(s["sv_outlier_reason"]).to_numpy()
    nal, flip = g["not_arms_length"].to_numpy(), g["flip"].to_numpy()
    # algorithm-kept: answered not arm's-length or flip, yet final 'Valid Sale' (pinned counts)
    assert (~algo).sum() == 5_342
    assert ((~algo & nal).sum(), (~algo & nal & ~final).sum()) == (1_132, 1_017)
    assert ((~algo & flip).sum(), (~algo & flip & ~final).sum()) == (431, 317)
    assert ((~algo & (nal | flip)).sum(), (~algo & (nal | flip) & ~final).sum()) == (1_480, 1_271)
    # algorithm-flagged and answered not arm's-length: all final outliers
    assert (algo & nal).sum() == (algo & nal & final).sum() == 561
    # every algorithm-kept sale with an outlier label is a 'Major Characteristic Change'
    assert (~algo & final).sum() == 587
    assert set(label[~algo & final]) == {"Major Characteristic Change"}


def test_multicard_documents_repeat_one_price(raw2026: pd.DataFrame) -> None:
    """Each card row repeats the document's full price; proration is a separate mechanism."""
    mc = raw2026["ind_pin_is_multicard"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    by_doc = raw2026[mc].groupby("doc_id")
    assert by_doc.ngroups == 2_985
    assert (by_doc["meta_sale_price"].nunique() == 1).all()
    assert (by_doc["pin_id"].nunique() == 1).all()
    pr = raw2026["ind_pin_is_prorated"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    rate = raw2026["meta_tieback_proration_rate"].to_numpy(dtype=float)
    assert (pr.sum(), (pr & (rate < 1)).sum(), (pr & (rate == 1)).sum()) == (812, 778, 34)
    assert not (~pr & (rate < 1)).any()


def test_filter_cascade_recomputed_from_raw_flags(raw2026: pd.DataFrame) -> None:
    """Rebuild the cascade from meta_class and the two raw flags, not from the stored flt_* columns."""
    cls = raw2026["meta_class"].astype(str)
    counts = cls.value_counts()
    small = set(counts[counts < 1_000].index)
    assert small == {"218", "219"}
    mc = raw2026["ind_pin_is_multicard"].astype("boolean")
    pr = raw2026["ind_pin_is_prorated"].astype("boolean")
    conditions = [
        ~cls.isin(small).to_numpy(),
        mc.notna().to_numpy(),
        (~mc).fillna(False).to_numpy(dtype=bool),
        pr.notna().to_numpy(),
        (~pr).fillna(False).to_numpy(dtype=bool),
    ]
    keep = np.ones(len(raw2026), dtype=bool)
    remaining = [len(raw2026)]
    for cond in conditions:
        keep &= cond
        remaining.append(int(keep.sum()))
    assert remaining == [405_195, 405_187, 405_184, 397_939, 397_939, 397_184]
    assert (keep == raw2026["in_sample"].to_numpy(dtype=bool)).all()
    stored = ["flt_class", "flt_multicard_known", "flt_single_card", "flt_prorated_known"]
    stored += ["flt_not_prorated"]
    for col, cond in zip(stored, conditions, strict=True):
        assert (raw2026[col].to_numpy(dtype=bool) == cond).all(), col


def test_filtered_by_year(sample2026: pd.DataFrame) -> None:
    assert len(sample2026) == 397_184
    assert sample2026["doc_id"].is_unique
    algo = sample2026["sv_algo_outlier"].astype(bool)
    final = sample2026["sv_is_outlier"].astype(bool)
    assert (~algo).sum() == 372_779
    assert (~final).sum() == 372_380
    for year, (rows, v_algo, v_final) in FILTERED_2026.items():
        m = sample2026["sale_year"] == year
        assert (m.sum(), (m & ~algo).sum(), (m & ~final).sum()) == (rows, v_algo, v_final), year
    t = sample2026["sale_year"].isin(TEST_YEARS)
    assert t.sum() == 206_822
    assert (t & ~algo).sum() == 194_238


def test_expected_columns(sample2026: pd.DataFrame, raw2026: pd.DataFrame) -> None:
    cols = set(sample2026.columns)
    need = set(F.feature_columns()) | {
        "meta_sale_price",
        "meta_sale_date",
        "pin_id",
        "doc_id",
        "sale_year",
    }
    need |= {"sv_is_outlier", "sv_algo_outlier", "sv_flag_type", "sv_has_review", *F.acs_columns()}
    assert need <= cols, sorted(need - cols)
    assert {"in_sample", "flt_class"} <= set(raw2026.columns)
    assert not {"in_sample", "flt_class"} & cols


def test_2025_vintage_file(raw2025: pd.DataFrame, sample2025: pd.DataFrame) -> None:
    schema = [n for n, _ in F.load_upstream_schema(2025)]
    assert len(schema) == 201
    assert not {"sv_outlier_reason", "sv_review_json"} & set(schema)
    assert len(raw2025) == 413_289
    assert raw2025["meta_sale_date"].min() == pd.Timestamp("2016-01-01")
    assert raw2025["meta_sale_date"].max() == pd.Timestamp("2024-12-27")
    assert not raw2025["sv_has_review"].any()
    # snapshot of the first measured run (2026-12-09); guards the optional R7 input
    assert len(sample2025) == 405_311
    assert (~sample2025["sv_algo_outlier"].astype(bool)).sum() == 381_079


def test_split_buckets(raw2026: pd.DataFrame, sample2026: pd.DataFrame, cfg: dict) -> None:
    """Salt-free split keys (docs/decisions.md 29): present, in range, one per home and document."""
    bits = int(cfg["splits"]["bucket_bits"])
    for df in (raw2026, sample2026):
        for c in ("pin_bucket", "doc_bucket"):
            assert df[c].notna().all(), c
            assert int(df[c].min()) >= 0 and int(df[c].max()) < 2**bits, c
    assert (raw2026.groupby("pin_id")["pin_bucket"].nunique() == 1).all()
    assert (raw2026.groupby("doc_id")["doc_bucket"].nunique() == 1).all()


@pytest.mark.parametrize(
    ("year", "kind"), [(2026, "all"), (2026, "sample"), (2025, "all"), (2025, "sample")]
)
def test_manifest_fingerprint_matches_interim_file(year: int, kind: str) -> None:
    """results/manifest.json holds only salt-free facts, and they match the files on disk."""
    path = D.interim_path(year, kind)
    if not path.exists():
        pytest.skip(f"{path.name} not found; run `make data` first")
    man = json.loads((RESULTS_DIR / "manifest.json").read_text())[str(year)]
    entry = man["interim_files"][kind]
    df = pd.read_parquet(path)
    assert (entry["rows"], entry["columns"]) == df.shape
    assert entry["content_fingerprint"] == D.content_fingerprint(df)
    assert not {"sha256", "bytes"} & set(entry)
    assert not {"fetched_at_utc", "read_seconds"} & set(man)
