"""Fetch one CCAO training file: version check, column-selective read, hashing, flags, filters.

    uv run python scripts/01_fetch.py --year 2026
    uv run python scripts/01_fetch.py --year 2025

Steps (spec section 3.2):
 0. HEAD the pinned object and compare ETag, Content-Length and x-amz-version-id with
    configs/default.yaml; abort on any difference (unless --allow-new-version).
 1. Read only the whitelisted features, the target and sale date, the two ID columns, the
    validation columns and a few audit columns (configs/features.yaml) from anonymous S3.
    Name and address columns are never requested.
 2. Replace meta_pin and meta_sale_document_num with salted SHA-256 integer IDs at once, and
    derive the salt-free split buckets (pin_bucket, doc_bucket) before the raw IDs are dropped.
 3. Add the algorithmic validation flag, the H3 flag type and the parsed 2025 review fields;
    apply the sample filters.
 4. Write data/interim/sales_<year>_all.parquet (every row, with filter flags) and
    data/interim/sales_<year>.parquet (the filtered sample). Record pins, counts and a salt-free
    content fingerprint of each file in results/manifest.json, the data-contract facts in
    results/data_<year>.json, and the run's volatile details (time, read seconds, bytes and
    SHA-256 of the salted files) in the untracked data/interim/fetch_<year>.json. A fresh clone
    with a new salt therefore rewrites the tracked files byte for byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from typing import Any

from avmcp.config import INTERIM_DIR, RESULTS_DIR, ROOT, cap_threads, load_config

cap_threads()

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from avmcp import data as D
from avmcp import features as F
from avmcp import fetch as FE

TRAIN_ONLY_YEARS = (2017, 2018, 2019, 2020)  # extra descriptive facts are computed on these only


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def live_schema(cfg: dict[str, Any], year: int) -> list[tuple[str, str]]:
    import pyarrow.fs as pafs

    s3 = pafs.S3FileSystem(anonymous=True, region=cfg["data"]["region"])
    sch = pq.read_schema(FE.s3_path(cfg, year), filesystem=s3)
    return [(f.name, str(f.type)) for f in sch]


def ihs_area_key(df: pd.DataFrame) -> dict[str, Any]:
    """Which area variable determines other_ihs_avg_year_index within a sale year (2017-2020 rows)."""
    pre = df[df["sale_year"].isin(TRAIN_ONLY_YEARS)]
    out: dict[str, Any] = {
        "years_checked": list(TRAIN_ONLY_YEARS),
        "rows_missing_index": int(pre["other_ihs_avg_year_index"].isna().sum()),
        "distinct_values_per_year": {
            str(int(y)): int(g.nunique())
            for y, g in pre.groupby("sale_year")["other_ihs_avg_year_index"]
        },
        "candidates": {},
    }
    for key in (
        "loc_census_tract_geoid",
        "meta_nbhd_code",
        "loc_census_puma_geoid",
        "meta_township_code",
        "loc_tax_municipality_name",
    ):
        g = (
            pre.dropna(subset=["other_ihs_avg_year_index"])
            .groupby(["sale_year", key], observed=True)["other_ihs_avg_year_index"]
            .nunique()
        )
        out["candidates"][key] = {
            "groups": int(len(g)),
            "max_distinct_index_values": int(g.max()),
            "share_groups_single_value": float((g == 1).mean()),
            "share_rows_in_multi_valued_groups": float(
                pre.set_index(["sale_year", key]).index.isin(g[g > 1].index).mean()
            ),
        }
    return out


def tract_vintage(df: pd.DataFrame) -> dict[str, Any]:
    """How the ACS tract keys line up with the 2019 tracts (income groups), on 2017-2020 rows."""
    pre = df[df["sale_year"].isin(TRAIN_ONLY_YEARS)]
    t19 = set(pre.loc[pre["sale_year"] == 2019, "loc_census_acs5_tract_geoid"].dropna())
    out: dict[str, Any] = {"years_checked": list(TRAIN_ONLY_YEARS), "by_sale_year": {}}
    for y, g in pre.groupby("sale_year"):
        out["by_sale_year"][str(int(y))] = {
            "tracts": int(g["loc_census_acs5_tract_geoid"].nunique()),
            "share_rows_tract_equals_acs_tract": float(
                (g["loc_census_tract_geoid"] == g["loc_census_acs5_tract_geoid"]).mean()
            ),
            "share_rows_in_a_2019_tract": float(g["loc_census_acs5_tract_geoid"].isin(t19).mean()),
            "share_rows_missing_acs_income": float(
                g["acs5_median_income_household_past_year"].isna().mean()
            ),
        }
    return out


def geography(df: pd.DataFrame) -> dict[str, Any]:
    """Townships by triad and classes by modeling group (labels for the glossary)."""
    towns = (
        df.groupby(["meta_triad_code", "meta_township_code"], observed=True)["meta_township_name"]
        .first()
        .reset_index()
    )
    out: dict[str, Any] = {"triads": {}, "modeling_groups": {}}
    for t, g in towns.groupby("meta_triad_code", observed=True):
        out["triads"][str(t)] = [
            [str(c), str(nm)]
            for c, nm in zip(g["meta_township_code"], g["meta_township_name"], strict=True)
        ]
    mg = df.groupby([df["meta_modeling_group"].astype(str), df["meta_class"].astype(str)]).size()
    for (grp, cls), k in mg.items():
        out["modeling_groups"].setdefault(grp, {})[cls] = int(k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--year", type=int, required=True, choices=[2025, 2026], help="assessment year of the file"
    )
    ap.add_argument(
        "--allow-new-version",
        action="store_true",
        help="fetch even if the pins differ, record the new pins and re-run the contract test",
    )
    args = ap.parse_args()
    cfg = load_config()
    year = args.year
    test_years = cfg["protocol"]["test_years"]

    # 0. version check -------------------------------------------------------------
    ver = FE.check_version(cfg, year, allow_new_version=args.allow_new_version)
    if ver["mismatches"]:
        print(
            "WARNING: pins differ from configs/default.yaml:\n  " + "\n  ".join(ver["mismatches"])
        )
    schema = live_schema(cfg, year)
    names = [n for n, _ in schema]
    cls = F.classify(names)
    if not cls.ok:
        sys.exit(
            f"Unclassified or duplicated columns in the {year} file: {cls.unclassified} {cls.duplicated}"
        )
    stored = F.load_upstream_schema(year)
    if schema != stored and not args.allow_new_version:
        sys.exit(f"The live {year} schema differs from configs/upstream_schema_{year}.json")
    columns = F.columns_to_read(names)
    print(f"[{year}] pins ok; reading {len(columns)} of {len(names)} columns")

    # 1. column-selective read ---------------------------------------------------------
    t0 = time.time()
    table = FE.read_columns(cfg, year, columns)
    read_seconds = time.time() - t0
    after = FE.check_version(cfg, year, allow_new_version=True)
    if after["observed"] != ver["observed"]:
        sys.exit("The S3 object changed during the read; re-run the fetch")

    # 2. hash the IDs, derive the salt-free split buckets, drop the raw values ---------------
    salt = D.load_or_create_salt()
    key, bits = cfg["splits"]["key"], int(cfg["splits"]["bucket_bits"])
    raw_pin = table.column("meta_pin").to_pylist()
    raw_doc = table.column("meta_sale_document_num").to_pylist()
    ids = {
        "pin_id": D.salted_ids(raw_pin, salt, "pin"),
        "doc_id": D.salted_ids(raw_doc, salt, "doc"),
        "pin_bucket": D.id_buckets(raw_pin, key, "pin", bits),
        "doc_bucket": D.id_buckets(raw_doc, key, "doc", bits),
    }
    del raw_pin, raw_doc
    table = table.drop_columns(["meta_pin", "meta_sale_document_num"])
    df = table.to_pandas(date_as_object=False, types_mapper={pa.bool_(): pd.BooleanDtype()}.get)
    del table
    for i, (name, values) in enumerate(ids.items()):
        df.insert(i, name, values)

    # 3. derived columns: sale year, validation flags, review fields -------------------------
    df["meta_sale_date"] = pd.to_datetime(df["meta_sale_date"])
    df["sale_year"] = df["meta_sale_date"].dt.year.astype("int16")
    flag_cfg = cfg["validation_flag"]
    D.check_known_reasons(df, flag_cfg)
    df["sv_algo_outlier"] = D.algorithmic_flag(df, flag_cfg["price_reasons"])
    df["sv_flag_type"] = D.flag_type(df, flag_cfg)
    review = D.parse_review(df.get("sv_review_json"), len(df))
    df = df.drop(columns=["sv_review_json"], errors="ignore")
    for c in review.columns:
        df[c] = review[c].to_numpy() if c == "sv_has_review" else review[c].array
    if "sv_outlier_reason" not in df:  # the 2025 file has no review fields
        df["sv_outlier_reason"] = pd.Series([None] * len(df), dtype="string")

    # 4. filters ---------------------------------------------------------------------------------
    keep, cascade = D.filter_cascade(df, cfg["filters"]["min_class_rows"])
    for c in keep.columns:
        df[c] = keep[c].to_numpy()
    sample = (
        df.loc[df["in_sample"].to_numpy()].drop(columns=list(keep.columns)).reset_index(drop=True)
    )
    # step 3 of the spec's filters is an assertion: each hashed document appears once
    assert sample["doc_id"].notna().all(), "filtered sample has rows without a document number"
    assert sample["doc_id"].is_unique, "a document appears more than once after the filters"
    for c in ("pin_id", "pin_bucket", "doc_bucket"):
        assert sample[c].notna().all(), f"filtered sample has rows without {c}"
    assert (sample["meta_sale_price"] > 0).all()

    raw = D.raw_summary(df)
    smp = D.sample_summary(sample, test_years)
    print(
        f"rows={raw['rows']} sales={raw['sales']} years={raw['sale_year_min']}..{raw['sale_year_max']} "
        f"townships={raw['townships']} nbhds={raw['neighborhoods']}"
    )
    print(f"rows={smp['rows']} validated={smp['validated_algorithmic']}")

    # write interim files ------------------------------------------------------------------------
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    files, local_files = {}, {}
    for kind, frame in (("all", df), ("sample", sample)):
        path = D.interim_path(year, kind)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="zstd")
        files[kind] = {
            "path": str(path.relative_to(ROOT)),
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "content_fingerprint": D.content_fingerprint(pd.read_parquet(path)),
        }
        # the file bytes hold the salted IDs, so their size and hash differ on every clone
        local_files[kind] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}

    # extra descriptive facts on the training-only years 2017-2020 ------------------------------
    pre = sample[sample["sale_year"].isin(TRAIN_ONLY_YEARS)]
    extras = {
        "flag_type_counts_2017_2020_filtered": {
            str(int(y)): {str(k): int(v) for k, v in g.value_counts().sort_index().items()}
            for y, g in pre.groupby("sale_year")["sv_flag_type"]
        },
        "ihs_index_area_key": ihs_area_key(df),
        "acs_tract_vintage_filtered": tract_vintage(sample),
    }

    summary = {
        "assessment_year": year,
        "note": "Data-contract facts and filter counts written by scripts/01_fetch.py; no model output.",
        "raw": raw,
        "filter_cascade": cascade,
        "sample": smp,
        "geography": geography(df),
        "extras_train_only_years": extras,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"data_{year}.json", "w") as f:
        json.dump(summary, f, indent=1, sort_keys=False)
        f.write("\n")

    manifest_path = RESULTS_DIR / "manifest.json"
    local_log = INTERIM_DIR / f"fetch_{year}.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[str(year)] = {
        "source": FE.object_url(cfg, year),
        "pins_expected": ver["expected"],
        "pins_observed": {k: ver["observed"][k] for k in ("etag", "content_length", "version_id")},
        "last_modified": ver["observed"]["last_modified"],
        "pin_mismatches": ver["mismatches"],
        "upstream_columns": len(names),
        "columns_read": len(columns),
        "never_read_columns_requested": sorted(set(columns) & set(F.never_read())),
        "rows_raw": raw["rows"],
        "sales_raw": raw["sales"],
        "rows_filtered": smp["rows"],
        "validated_filtered": smp["validated_algorithmic"],
        "interim_files": files,
        "content_fingerprint_method": (
            "avmcp.data.content_fingerprint: SHA-256 over every column except the salted pin_id "
            "and doc_id (pandas hash_pandas_object), plus their grouping as first-appearance codes; "
            "the same under any salt"
        ),
        "volatile_details": str(local_log.relative_to(ROOT)),
        "versions": {"pyarrow": pa.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    manifest = dict(sorted(manifest.items()))
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    local = {
        "note": "Untracked: details of this machine's last fetch, which differ between runs or salts.",
        "fetched_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "read_seconds": round(read_seconds, 1),
        "interim_files": local_files,
    }
    local_log.write_text(json.dumps(local, indent=1) + "\n")
    print(
        f"[{year}] wrote {files['all']['path']} and {files['sample']['path']} ({read_seconds:.0f} s read)"
    )

    if args.allow_new_version and ver["mismatches"]:
        print(
            "New pins recorded in results/manifest.json; update configs/default.yaml after review."
        )
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-m",
                "slow",
                "tests/test_contract.py",
                "tests/test_flags.py",
            ],
            cwd=ROOT,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
