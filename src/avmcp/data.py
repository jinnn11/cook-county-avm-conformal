"""Hashing, the algorithmic validation flag, the sample filters and data-contract summaries.

Nothing here fits a model or looks at model outputs. Row-level data stays in data/interim.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from avmcp.config import INTERIM_DIR, ROOT

REASON_COLS = ("sv_outlier_reason1", "sv_outlier_reason2", "sv_outlier_reason3")
FLAG_TYPES = ("valid", "a_price_only", "b_price_nonmarket", "c_price_supplementary")
REVIEW_KEYS = ("is_arms_length", "is_flip", "has_characteristic_change", "has_class_change")


# --------------------------------------------------------------------------- hashing


def load_or_create_salt(path: Path | None = None) -> bytes:
    """Read the git-ignored salt, creating a random one on first use."""
    path = ROOT / ".salt" if path is None else Path(path)
    if not path.exists():
        path.write_text(secrets.token_hex(32) + "\n")
        os.chmod(path, 0o600)
    salt = path.read_text().strip()
    if len(salt) < 32:
        raise ValueError(f"salt in {path} is too short")
    return salt.encode()


def _is_missing(v: object) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def salted_ids(values: list[str | None], salt: bytes, domain: str) -> pd.Series:
    """Salted SHA-256 of each value, as a nullable int64 (first 8 bytes of the digest).

    `domain` separates ID types, so a PIN and a document number never share a hash. The values
    change with the salt, so nothing random may be derived from them (see `id_buckets`).
    """
    prefix = salt + b"\x00" + domain.encode() + b"\x00"
    out = np.zeros(len(values), dtype=np.int64)
    missing = np.zeros(len(values), dtype=bool)
    for i, v in enumerate(values):
        if _is_missing(v):
            missing[i] = True
            continue
        digest = hashlib.sha256(prefix + str(v).strip().encode()).digest()
        out[i] = int.from_bytes(digest[:8], "big", signed=True)
    return pd.Series(pd.arrays.IntegerArray(out, missing))


def id_buckets(values: list[str | None], key: str, domain: str, bits: int) -> pd.Series:
    """Salt-free split key: a `bits`-bit bucket of SHA-256(key, domain, raw ID), nullable int32.

    `key` is a fixed, public string (configs/default.yaml, `splits.key`), so the bucket of a home is
    the same on every machine and every clone, unlike the salted IDs. With 2**14 buckets every
    bucket holds several PINs (raw_summary reports the range), so a bucket is not an identifier;
    it only decides which side of a random split a home falls on (avmcp.splits). Computed at fetch
    time, before the raw IDs are dropped.
    """
    if not 1 <= bits <= 30:
        raise ValueError("bits must be between 1 and 30")
    prefix = key.encode() + b"\x00" + domain.encode() + b"\x00"
    out = np.zeros(len(values), dtype=np.int32)
    missing = np.zeros(len(values), dtype=bool)
    for i, v in enumerate(values):
        if _is_missing(v):
            missing[i] = True
            continue
        digest = hashlib.sha256(prefix + str(v).strip().encode()).digest()
        out[i] = int.from_bytes(digest[:4], "big") >> (32 - bits)
    return pd.Series(pd.arrays.IntegerArray(out, missing))


def content_fingerprint(df: pd.DataFrame, salted: tuple[str, ...] = ("pin_id", "doc_id")) -> str:
    """SHA-256 of a table's content that does not depend on the salt.

    Every column except the salted IDs enters through pandas' `hash_pandas_object` (with its name
    and dtype, in column order). The salted IDs enter only through their grouping: the codes of
    `pd.factorize` in order of first appearance, which are the same under any salt. So a fresh
    clone with a new `.salt` reproduces the fingerprint, while any change to the rows, the columns
    or which rows share a PIN or a document changes it.
    """
    h = hashlib.sha256(f"rows={len(df)}\n".encode())
    for col in df.columns:
        s = df[col]
        if col in salted:
            codes, _ = pd.factorize(s, sort=False, use_na_sentinel=True)
            kind, arr = "first-appearance codes", codes.astype(np.int64)
        else:
            kind, arr = str(s.dtype), pd.util.hash_pandas_object(s, index=False).to_numpy()
        h.update(f"{col}\x00{kind}\x00".encode())
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ validation flag


def reason_catalog(df: pd.DataFrame) -> dict[str, int]:
    """Count of rows carrying each reason string in any of sv_outlier_reason1-3."""
    counts: dict[str, int] = {}
    for col in REASON_COLS:
        for k, v in df[col].dropna().value_counts().items():
            counts[str(k)] = counts.get(str(k), 0) + int(v)
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def check_known_reasons(df: pd.DataFrame, flag_cfg: dict[str, Any]) -> None:
    known = (
        set(flag_cfg["price_reasons"])
        | set(flag_cfg["non_market_reasons"])
        | set(flag_cfg["supplementary_reasons"])
    )
    unknown = sorted(set(reason_catalog(df)) - known)
    if unknown:
        raise ValueError(f"unclassified sale-validation reasons: {unknown}")


def _any_reason(df: pd.DataFrame, reasons: list[str]) -> np.ndarray:
    m = np.zeros(len(df), dtype=bool)
    for col in REASON_COLS:
        m |= df[col].isin(reasons).to_numpy(dtype=bool)
    return m


def algorithmic_flag(df: pd.DataFrame, price_reasons: list[str]) -> np.ndarray:
    """True when any price reason appears in sv_outlier_reason1-3 (same rule in every year)."""
    return _any_reason(df, price_reasons)


def flag_type(df: pd.DataFrame, flag_cfg: dict[str, Any]) -> pd.Categorical:
    """H3 groups: (a) price only, (b) price plus a non-market reason, (c) price plus only
    'Non-person sale' / 'Statistical Anomaly'. Unflagged rows are 'valid'."""
    price = _any_reason(df, flag_cfg["price_reasons"])
    nonmarket = _any_reason(df, flag_cfg["non_market_reasons"])
    supp = _any_reason(df, flag_cfg["supplementary_reasons"])
    out = np.where(
        ~price,
        "valid",
        np.where(
            nonmarket, "b_price_nonmarket", np.where(supp, "c_price_supplementary", "a_price_only")
        ),
    )
    return pd.Categorical(out, categories=FLAG_TYPES)


def parse_review(json_col: pd.Series | None, n: int) -> pd.DataFrame:
    """Expand sv_review_json (2026 file only) into four columns; NA where there is no review."""
    out = pd.DataFrame(
        {
            "sv_has_review": np.zeros(n, dtype=bool),
            "sv_review_is_arms_length": pd.array([pd.NA] * n, dtype="boolean"),
            "sv_review_is_flip": pd.array([pd.NA] * n, dtype="boolean"),
            "sv_review_has_class_change": pd.array([pd.NA] * n, dtype="boolean"),
            "sv_review_characteristic_change": pd.Series([None] * n, dtype="string"),
        }
    )
    if json_col is None:
        return out
    present = json_col.notna().to_numpy()
    idx = np.flatnonzero(present)
    parsed = [json.loads(s) for s in json_col.to_numpy()[idx]]
    for d in parsed:
        if set(d) != set(REVIEW_KEYS):
            raise ValueError(f"unexpected review keys: {sorted(d)}")
    out.loc[idx, "sv_has_review"] = True
    out.loc[idx, "sv_review_is_arms_length"] = [bool(d["is_arms_length"]) for d in parsed]
    out.loc[idx, "sv_review_is_flip"] = [bool(d["is_flip"]) for d in parsed]
    out.loc[idx, "sv_review_has_class_change"] = [bool(d["has_class_change"]) for d in parsed]
    out.loc[idx, "sv_review_characteristic_change"] = [
        str(d["has_characteristic_change"]) for d in parsed
    ]
    return out


def final_review_label(sv_outlier_reason: pd.Series) -> pd.Series:
    """The final review label from 'Review: <label>[, Algorithm: ...]'; NA without a review.

    This is the CCAO's label after its rule combines the analyst's answers with the algorithm
    (`final_label_rule`), not the analyst's own answers: a sale the analyst judged not
    arm's-length or a flip still reads 'Valid Sale' when the algorithm kept it. Use it only to
    report the final label; group sales by the answers with `analyst_review_groups`.
    """
    s = sv_outlier_reason.astype("string")
    is_review = s.str.startswith("Review: ").fillna(False)
    lab = s.str.removeprefix("Review: ").str.split(", Algorithm:", n=1).str[0]
    return lab.where(is_review, pd.NA)


REVIEW_ANSWER_GROUPS = (
    "not_arms_length",
    "flip",
    "not_arms_length_or_flip",
    "major_characteristic_change",
    "minor_characteristic_change",
    "class_change",
    "analyst_valid",
)


def analyst_review_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Groups for the 2025 human-review cross-check, from the analyst's answers (sv_review_json).

    These answers, not the final label, define the cross-check groups (PREREGISTRATION.md,
    Amendment 1). The groups overlap, and every column is False on rows without a review.
    `analyst_valid` means arm's-length, not a flip, no major characteristic change and no class
    change (a minor characteristic change is allowed, as in the CCAO's own label).
    """
    has = df["sv_has_review"].to_numpy(dtype=bool)

    def answer(col: str, value: object) -> np.ndarray:
        return (df[col] == value).fillna(False).to_numpy(dtype=bool) & has

    not_arms = answer("sv_review_is_arms_length", False)
    flip = answer("sv_review_is_flip", True)
    major = answer("sv_review_characteristic_change", "yes_major")
    cls = answer("sv_review_has_class_change", True)
    return pd.DataFrame(
        {
            "not_arms_length": not_arms,
            "flip": flip,
            "not_arms_length_or_flip": not_arms | flip,
            "major_characteristic_change": major,
            "minor_characteristic_change": answer("sv_review_characteristic_change", "yes_minor"),
            "class_change": cls,
            "analyst_valid": has & ~not_arms & ~flip & ~major & ~cls,
        },
        index=df.index,
    )


def final_label_rule(df: pd.DataFrame) -> pd.Series:
    """The final review label rebuilt from the analyst's answers and the algorithmic flag.

    The rule, which reproduces the published label on every reviewed row of the pinned 2026 file
    (results/data_2026.json; tests/test_contract.py), is asymmetric:
      1. a major characteristic change or a class change gives 'Major Characteristic Change',
         whatever the algorithm said;
      2. otherwise, if the algorithm flagged the price: a flip gives 'Flip', a sale that is not
         arm's-length 'Non-Arms-Length', and any other sale 'Valid Sale' (the analyst clears it);
      3. otherwise the sale stays 'Valid Sale', even if the analyst answered not arm's-length or
         flip: those answers count only when the algorithm also flagged the price.
    NA on rows without a review.
    """
    g = analyst_review_groups(df)
    algo = df["sv_algo_outlier"].to_numpy(dtype=bool)
    lab = np.select(
        [
            (g["major_characteristic_change"] | g["class_change"]).to_numpy(),
            algo & g["flip"].to_numpy(),
            algo & g["not_arms_length"].to_numpy(),
        ],
        ["Major Characteristic Change", "Flip", "Non-Arms-Length"],
        default="Valid Sale",
    )
    out = pd.Series(lab, index=df.index, dtype="string")
    return out.where(df["sv_has_review"].to_numpy(dtype=bool), pd.NA)


def review_answers_by_flag(df: pd.DataFrame) -> dict[str, Any]:
    """Counts of the analyst's answers by algorithmic flag, with the final outcome of each group."""
    has = df["sv_has_review"].to_numpy(dtype=bool)
    algo = df["sv_algo_outlier"].to_numpy(dtype=bool)
    final = df["sv_is_outlier"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    groups = analyst_review_groups(df)
    lab = final_review_label(df["sv_outlier_reason"])
    out: dict[str, Any] = {}
    for side, m in (("algorithm_valid", has & ~algo), ("algorithm_flagged", has & algo)):
        cells = {"reviewed": m} | {g: m & groups[g].to_numpy() for g in REVIEW_ANSWER_GROUPS}
        out[side] = {
            g: {
                "sales": int(c.sum()),
                "final_outlier": int((c & final).sum()),
                "final_valid": int((c & ~final).sum()),
            }
            for g, c in cells.items()
        }
        out[side]["final_label_counts"] = {str(k): int(v) for k, v in lab[m].value_counts().items()}
    return out


# --------------------------------------------------------------------------- filters


def filter_cascade(
    df: pd.DataFrame, min_class_rows: int
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply the sample filters in order and return per-step keep columns and counts.

    1. drop property classes with fewer than `min_class_rows` rows in the file;
    2. keep single-card, non-prorated parcels (missing flags are dropped, counted separately);
    3. (assertion, checked by the caller) each hashed document ID appears once.
    """
    n = len(df)
    class_counts = df["meta_class"].astype("string").value_counts()
    small = sorted(str(c) for c in class_counts[class_counts < min_class_rows].index)
    keep = pd.DataFrame(index=df.index)
    keep["flt_class"] = ~df["meta_class"].astype("string").isin(small).to_numpy(dtype=bool)
    mc = df["ind_pin_is_multicard"].astype("boolean")
    pr = df["ind_pin_is_prorated"].astype("boolean")
    keep["flt_multicard_known"] = mc.notna().to_numpy(dtype=bool)
    keep["flt_single_card"] = (~mc).fillna(False).to_numpy(dtype=bool)
    keep["flt_prorated_known"] = pr.notna().to_numpy(dtype=bool)
    keep["flt_not_prorated"] = (~pr).fillna(False).to_numpy(dtype=bool)

    steps = [
        (
            "flt_class",
            f"drop classes with fewer than {min_class_rows:,} rows: {', '.join(small) or 'none'}",
        ),
        ("flt_multicard_known", "drop rows with a missing multi-card flag"),
        ("flt_single_card", "drop multi-card rows (ind_pin_is_multicard == True)"),
        ("flt_prorated_known", "drop rows with a missing proration flag"),
        ("flt_not_prorated", "drop prorated rows (ind_pin_is_prorated == True)"),
    ]
    cascade = [{"step": "start", "rule": "all rows in the file", "dropped": 0, "remaining": n}]
    running = np.ones(n, dtype=bool)
    for col, rule in steps:
        new = running & keep[col].to_numpy()
        cascade.append(
            {
                "step": col,
                "rule": rule,
                "dropped": int(running.sum() - new.sum()),
                "remaining": int(new.sum()),
            }
        )
        running = new
    keep["in_sample"] = running
    return keep, cascade


# ------------------------------------------------------------------------- summaries


def _year_table(df: pd.DataFrame, cols: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for y, g in df.groupby("sale_year", sort=True):
        out[str(int(y))] = {k: f(g) for k, f in cols.items()}
    return out


def _bucket_sizes(df: pd.DataFrame) -> dict[str, Any]:
    homes = df[["pin_id", "pin_bucket"]].dropna().drop_duplicates()
    per_bucket = homes.groupby("pin_bucket").size()
    return {
        "distinct_pins": int(homes["pin_id"].nunique()),
        "buckets_used": int(len(per_bucket)),
        "pins_per_bucket_min": int(per_bucket.min()),
        "pins_per_bucket_median": float(per_bucket.median()),
        "pins_per_bucket_max": int(per_bucket.max()),
    }


def raw_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Data-contract facts about the file before the project's filters (spec section 3.3)."""
    price = df["meta_sale_price"].to_numpy(dtype=float)
    mc = df["ind_pin_is_multicard"].astype("boolean")
    doc = df["doc_id"]
    dup = doc.duplicated(keep=False) & doc.notna()
    mc_true = mc.fillna(False).to_numpy(dtype=bool)
    by_doc = df.loc[mc_true].groupby("doc_id")
    pr = df["ind_pin_is_prorated"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    rate = df["meta_tieback_proration_rate"].to_numpy(dtype=float)
    sale_year = df["sale_year"].to_numpy()
    acs_year = pd.to_numeric(df["loc_census_acs5_data_year"], errors="coerce")
    offset = acs_year - sale_year
    has_review = df["sv_has_review"].to_numpy(dtype=bool)
    algo = df["sv_algo_outlier"].to_numpy(dtype=bool)
    final = df["sv_is_outlier"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    nr = ~has_review
    run_missing = df["sv_run_id"].isna().to_numpy()
    out: dict[str, Any] = {
        "rows": int(len(df)),
        "sales": int(doc.nunique()),
        "rows_missing_document_number": int(doc.isna().sum()),
        "sale_year_min": int(sale_year.min()),
        "sale_year_max": int(sale_year.max()),
        "sale_date_min": str(df["meta_sale_date"].min().date()),
        "sale_date_max": str(df["meta_sale_date"].max().date()),
        "townships": int(df["meta_township_code"].nunique()),
        "neighborhoods": int(df["meta_nbhd_code"].nunique()),
        "by_sale_year": _year_table(
            df,
            {
                "rows": len,
                "share_sv_is_outlier": lambda g: float(g["sv_is_outlier"].astype(bool).mean()),
                "median_price": lambda g: float(np.median(g["meta_sale_price"])),
            },
        ),
        "classes": {
            str(k): int(v)
            for k, v in df["meta_class"].astype("string").value_counts().sort_index().items()
        },
        "modeling_group_of_small_classes": {
            str(k): sorted(map(str, v.unique()))
            for k, v in df.groupby(df["meta_class"].astype("string"))["meta_modeling_group"]
            if k in ("218", "219")
        },
        "price": {
            "min": float(price.min()),
            "p01": float(np.percentile(price, 1)),
            "p50": float(np.percentile(price, 50)),
            "p99": float(np.percentile(price, 99)),
            "max": float(price.max()),
        },
        "multicard": {
            "rows_true": int(mc_true.sum()),
            "rows_missing_flag": int(mc.isna().sum()),
            "documents_with_multicard_rows": int(doc[mc_true].nunique()),
            "rows_with_duplicated_document": int(dup.sum()),
            "duplicated_documents_only_on_multicard_rows": bool(
                (mc_true | ~dup.to_numpy(dtype=bool)).all()
            ),
            # each card row repeats the document's full sale price (it is not split across cards)
            "documents_with_more_than_one_price": int(
                (by_doc["meta_sale_price"].nunique() > 1).sum()
            ),
            "documents_spanning_more_than_one_pin": int((by_doc["pin_id"].nunique() > 1).sum()),
            "documents_with_one_row_per_card": int(
                (by_doc.size() == by_doc["meta_pin_num_cards"].first()).sum()
            ),
        },
        # prorated rows: parcels sold together with other parcels (meta_tieback_proration_rate)
        "proration": {
            "rows": int(pr.sum()),
            "rate_below_1": int((pr & (rate < 1)).sum()),
            "rate_equal_1": int((pr & (rate == 1)).sum()),
            "rows_also_multicard": int((pr & mc_true).sum()),
            "unprorated_rows_with_rate_below_1": int((~pr & (rate < 1)).sum()),
        },
        # salt-free split keys: how many homes share a bucket (a bucket must not be an identifier)
        "split_buckets": _bucket_sizes(df),
        "meta_year_equals_sale_year": int((pd.to_numeric(df["meta_year"]) == sale_year).sum()),
        "acs5_data_year_minus_sale_year": {
            str(int(k)): int(v)
            for k, v in offset.dropna().astype(int).value_counts().sort_index().items()
        },
        "acs5_data_year_missing": int(acs_year.isna().sum()),
        "acs5_data_year_by_sale_year": {
            str(int(y)): {
                str(int(k)): int(v) for k, v in g.dropna().astype(int).value_counts().items()
            }
            for y, g in acs_year.groupby(sale_year)
        },
        "validation": {
            "reason_catalog_rows": reason_catalog(df),
            "rows_without_validation_run": int(run_missing.sum()),
            "rows_without_validation_run_single_card": int(
                (run_missing & (~mc).fillna(False).to_numpy(dtype=bool)).sum()
            ),
            "rows_without_validation_run_flagged": int((run_missing & final).sum()),
            "rows_with_review": int(has_review.sum()),
            "algorithmic_vs_final_on_unreviewed_rows": {
                "valid_valid": int((nr & ~algo & ~final).sum()),
                "valid_flagged": int((nr & ~algo & final).sum()),
                "flagged_valid": int((nr & algo & ~final).sum()),
                "flagged_flagged": int((nr & algo & final).sum()),
            },
        },
    }
    if has_review.any():
        rv = df.loc[has_review]
        out["validation"]["review"] = {
            "sale_years": sorted(int(y) for y in rv["sale_year"].unique()),
            "sale_date_min": str(rv["meta_sale_date"].min().date()),
            "sale_date_max": str(rv["meta_sale_date"].max().date()),
            "share_of_year_rows": float(
                has_review.sum() / (sale_year == rv["sale_year"].iloc[0]).sum()
            ),
            "all_reasons_start_with_review": bool(
                rv["sv_outlier_reason"].astype("string").str.startswith("Review:").all()
            ),
            "final_label_counts": {
                str(k): int(v)
                for k, v in final_review_label(rv["sv_outlier_reason"]).value_counts().items()
            },
            "final_label_rule_matches": int(
                (final_label_rule(rv) == final_review_label(rv["sv_outlier_reason"])).sum()
            ),
            "final_outlier_iff_label_not_valid": bool(
                (
                    rv["sv_is_outlier"].astype(bool).to_numpy()
                    == (final_review_label(rv["sv_outlier_reason"]) != "Valid Sale").to_numpy()
                ).all()
            ),
            "characteristic_change_counts": {
                str(k): int(v)
                for k, v in rv["sv_review_characteristic_change"].value_counts().items()
            },
        }
    return out


def sample_summary(df: pd.DataFrame, test_years: list[int]) -> dict[str, Any]:
    """Counts for the filtered sample: per-year sizes and validated counts (spec section 3.3)."""
    algo = df["sv_algo_outlier"].to_numpy(dtype=bool)
    final = df["sv_is_outlier"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    in_test = df["sale_year"].isin(test_years).to_numpy()
    out: dict[str, Any] = {
        "rows": int(len(df)),
        "validated_algorithmic": int((~algo).sum()),
        "validated_final": int((~final).sum()),
        "by_sale_year": _year_table(
            df,
            {
                "rows": len,
                "validated_algorithmic": lambda g: int((~g["sv_algo_outlier"].astype(bool)).sum()),
                "validated_final": lambda g: int((~g["sv_is_outlier"].astype(bool)).sum()),
                "share_flagged_algorithmic": lambda g: float(
                    g["sv_algo_outlier"].astype(bool).mean()
                ),
            },
        ),
        "test_years": {
            "years": list(test_years),
            "rows": int(in_test.sum()),
            "validated_algorithmic": int((in_test & ~algo).sum()),
        },
        "rows_without_validation_run": int(df["sv_run_id"].isna().sum()),
    }
    has_review = df["sv_has_review"].to_numpy(dtype=bool)
    if has_review.any():
        lab = final_review_label(df["sv_outlier_reason"])
        out["review"] = {
            "rows_with_review": int(has_review.sum()),
            "algorithm_flagged": int((has_review & algo).sum()),
            "algorithm_flagged_final_valid": int((has_review & algo & ~final).sum()),
            "algorithm_valid": int((has_review & ~algo).sum()),
            "algorithm_valid_final_outlier": int((has_review & ~algo & final).sum()),
            "algorithm_valid_final_outlier_labels": {
                str(k): int(v) for k, v in lab[has_review & ~algo & final].value_counts().items()
            },
            "final_label_counts": {
                str(k): int(v) for k, v in lab[has_review].value_counts().items()
            },
            "final_label_rule_matches": int(
                (final_label_rule(df)[has_review] == lab[has_review]).sum()
            ),
            "answers_by_algorithmic_flag": review_answers_by_flag(df),
        }
    return out


# --------------------------------------------------------------------------- loaders


def interim_path(year: int, kind: str = "sample") -> Path:
    """kind='sample' is the filtered modeling sample; kind='all' keeps every row with filter flags."""
    suffix = "" if kind == "sample" else "_all"
    return INTERIM_DIR / f"sales_{year}{suffix}.parquet"


def load_sales(
    year: int = 2026, kind: str = "sample", columns: list[str] | None = None
) -> pd.DataFrame:
    path = interim_path(year, kind)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `make data` first")
    return pd.read_parquet(path, columns=columns)
