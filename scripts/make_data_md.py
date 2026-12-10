"""Fill the generated blocks of DATA.md from results/data_<year>.json, results/manifest.json,
results/point_metrics.json (section 13), results/secondary.json (the test years' ACS vintages) and
the demo's docs/data/*.json (section 14).

    uv run python scripts/make_data_md.py

Every number in a block between `<!-- BEGIN GENERATED: name -->` and `<!-- END GENERATED: name -->`
comes from those files; the prose around the blocks is written by hand and holds no counts.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

from avmcp import features as F
from avmcp.config import RESULTS_DIR, ROOT, load_config

DATA_MD = ROOT / "DATA.md"


def n(x: float | int) -> str:
    return f"{int(x):,}"


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def money(x: float) -> str:
    return f"${x:,.0f}"


def table(header: list[str], rows: list[list[Any]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def load(year: int) -> dict[str, Any]:
    with open(RESULTS_DIR / f"data_{year}.json") as f:
        return json.load(f)


def block_sources(man: dict, cfg: dict) -> str:
    rows = []
    for y in ("2026", "2025"):
        m, f = man[y], cfg["data"]["files"][int(y)]
        rows.append(
            [
                y,
                f["role"],
                f"`{f['key']}`",
                n(m["pins_observed"]["content_length"]),
                f"`{m['pins_observed']['etag']}`",
                f"`{m['pins_observed']['version_id']}`",
                m["last_modified"],
                f"{n(m['rows_raw'])} x {m['upstream_columns']}",
                m["columns_read"],
            ]
        )
    head = ["Assessment year", "Role", "S3 key", "Bytes", "ETag", "versionId", "Last modified"]
    head += ["Rows x columns", "Columns read"]
    pins_ok = all(not man[y]["pin_mismatches"] for y in ("2026", "2025"))
    note = (
        "\n\nThe HEAD checks before and after the last fetch matched every pin."
        if pins_ok
        else "\n\n**The last fetch saw pin mismatches; see results/manifest.json.**"
    )
    return table(head, rows, align="lllrlllrr") + note


def block_columns() -> str:
    s26 = F.load_upstream_schema(2026)
    cats = F.categorical_features(s26)
    rows = [
        ["Model features (whitelist)", len(F.feature_columns())],
        ["of which categorical (string or dictionary upstream)", len(cats)],
        ["of which numeric or boolean", len(F.numeric_features(s26))],
        ["Target and sale date", 2],
        ["Excluded, with a reason (configs/features.yaml)", len(F.excluded_flat())],
        ["Upstream columns in the 2026 file", len(s26)],
        ["Upstream columns in the 2025 file", len(F.load_upstream_schema(2025))],
    ]
    groups = [
        [f"`{name}`", len(cols), F.spec()["excluded"][name]["reason"]]
        for name, cols in F.excluded_columns().items()
    ]
    return (
        table(["Columns", "Count"], rows)
        + "\n\nExcluded groups:\n\n"
        + table(["Group", "Columns", "Reason"], groups, align="lrl")
    )


def block_cascade(d: dict) -> str:
    rows = [[s["step"], s["rule"], n(s["dropped"]), n(s["remaining"])] for s in d["filter_cascade"]]
    smp = d["sample"]
    rows.append(
        [
            "assertion",
            "each hashed document ID appears once in the filtered sample",
            "0",
            n(smp["rows"]),
        ]
    )
    rows.append(
        [
            "validation flag",
            "validated = no price reason in sv_outlier_reason1-3 (algorithmic flag)",
            n(smp["rows"] - smp["validated_algorithmic"]),
            n(smp["validated_algorithmic"]),
        ]
    )
    return table(["Step", "Rule", "Rows dropped", "Rows left"], rows, align="llrr")


def block_raw_by_year(d: dict) -> str:
    raw = d["raw"]
    rows = [
        [y, n(v["rows"]), pct(v["share_sv_is_outlier"]), money(v["median_price"])]
        for y, v in raw["by_sale_year"].items()
    ]
    rows.append(["**All**", f"**{n(raw['rows'])}**", "", ""])
    return table(["Sale year", "Rows", "Flagged by `sv_is_outlier`", "Median price"], rows)


def block_raw_facts(d: dict) -> str:
    r = d["raw"]
    mc = r["multicard"]
    p = r["price"]
    small = ", ".join(
        f"{c} ({r['classes'][c]} row{'s' if r['classes'][c] != 1 else ''}, modeling group {'/'.join(g)})"
        for c, g in r["modeling_group_of_small_classes"].items()
    )
    pr = r["proration"]
    sb = r["split_buckets"]
    lines = [
        f"- Rows {n(r['rows'])}; distinct sale documents (sales) {n(r['sales'])}; "
        f"rows without a document number {n(r['rows_missing_document_number'])}.",
        f"- Sale dates {r['sale_date_min']} to {r['sale_date_max']}; "
        f"{r['townships']} townships; {r['neighborhoods']} neighborhoods (`meta_nbhd_code`).",
        f"- Multi-card rows {n(mc['rows_true'])}, belonging to {n(mc['documents_with_multicard_rows'])} "
        f"sale documents; rows with a missing multi-card flag {n(mc['rows_missing_flag'])}; "
        f"rows whose document number repeats {n(mc['rows_with_duplicated_document'])}, all of them "
        f"multi-card: {'yes' if mc['duplicated_documents_only_on_multicard_rows'] else 'NO'}.",
        f"- Multi-card documents with more than one sale price across their rows: "
        f"{n(mc['documents_with_more_than_one_price'])} (every card row repeats the full price); "
        f"spanning more than one PIN: {n(mc['documents_spanning_more_than_one_pin'])}; with one row "
        f"per card (`meta_pin_num_cards`): {n(mc['documents_with_one_row_per_card'])} of "
        f"{n(mc['documents_with_multicard_rows'])}.",
        f"- Salt-free split buckets (`pin_bucket`): {n(sb['distinct_pins'])} distinct PINs in "
        f"{n(sb['buckets_used'])} buckets, {n(sb['pins_per_bucket_min'])} to "
        f"{n(sb['pins_per_bucket_max'])} PINs per bucket (median {sb['pins_per_bucket_median']:g}).",
        f"- Prorated rows {n(pr['rows'])}: `meta_tieback_proration_rate` below 1 on "
        f"{n(pr['rate_below_1'])} and equal to 1 on {n(pr['rate_equal_1'])}; also multi-card "
        f"{n(pr['rows_also_multicard'])}; rows not flagged as prorated with a rate below 1: "
        f"{n(pr['unprorated_rows_with_rate_below_1'])}.",
        f"- Price: minimum {money(p['min'])}, 1st percentile {money(p['p01'])}, median "
        f"{money(p['p50'])}, 99th percentile {money(p['p99'])}, maximum {money(p['max'])}.",
        f"- Classes with fewer than 1,000 rows: {small}.",
        f"- `meta_year` equals the sale year on {n(r['meta_year_equals_sale_year'])} of "
        f"{n(r['rows'])} rows.",
    ]
    classes = [[c, n(k)] for c, k in r["classes"].items()]
    return "\n".join(lines) + "\n\nRows by property class:\n\n" + table(["Class", "Rows"], classes)


def block_filtered_by_year(d: dict) -> str:
    smp = d["sample"]
    rows = [
        [
            y,
            n(v["rows"]),
            n(v["validated_algorithmic"]),
            n(v["validated_final"]),
            pct(v["share_flagged_algorithmic"]),
        ]
        for y, v in smp["by_sale_year"].items()
    ]
    rows.append(
        [
            "**Total**",
            f"**{n(smp['rows'])}**",
            f"**{n(smp['validated_algorithmic'])}**",
            f"**{n(smp['validated_final'])}**",
            "",
        ]
    )
    t = smp["test_years"]
    head = ["Sale year", "Filtered sales", "Validated (algorithmic flag)"]
    head += ["Validated (final flag)", "Flagged (algorithmic)"]
    return (
        table(head, rows)
        + f"\n\nTest years {t['years'][0]}-{t['years'][-1]}: {n(t['rows'])} filtered sales, "
        f"{n(t['validated_algorithmic'])} validated under the algorithmic flag. "
        f"Filtered rows with no sale-validation run (`sv_run_id` missing): "
        f"{n(smp['rows_without_validation_run'])}; they carry no reason and count as validated."
    )


def block_validation(d: dict) -> str:
    v = d["raw"]["validation"]
    ct = v["algorithmic_vs_final_on_unreviewed_rows"]
    cfg = load_config()["validation_flag"]
    kind = {r: "price" for r in cfg["price_reasons"]}
    kind |= {r: "non-market (H3 group b)" for r in cfg["non_market_reasons"]}
    kind |= {r: "supplementary (H3 group c)" for r in cfg["supplementary_reasons"]}
    cat = [
        [f"`{r}`", kind.get(r, "UNCLASSIFIED"), n(c)] for r, c in v["reason_catalog_rows"].items()
    ]
    lines = [
        table(["Reason string", "Kind", "Rows carrying it (all 2026 rows)"], cat, align="llr"),
        "",
        "Algorithmic flag against the published `sv_is_outlier`, on every row without a human review:",
        "",
        table(
            ["", "sv_is_outlier = False", "sv_is_outlier = True"],
            [
                ["algorithmic flag = False", n(ct["valid_valid"]), n(ct["valid_flagged"])],
                ["algorithmic flag = True", n(ct["flagged_valid"]), n(ct["flagged_flagged"])],
            ],
        ),
        "",
        f"Rows with no sale-validation run (`sv_run_id` missing): {n(v['rows_without_validation_run'])}, "
        f"of which single-card {n(v['rows_without_validation_run_single_card'])}; "
        f"flagged among them: {n(v['rows_without_validation_run_flagged'])}.",
    ]
    return "\n".join(lines)


REVIEW_ROWS = {
    "reviewed": "All reviewed sales",
    "not_arms_length": "Not arm's-length (`is_arms_length` false)",
    "flip": "Flip (`is_flip` true)",
    "not_arms_length_or_flip": "Not arm's-length, or flip",
    "major_characteristic_change": "Major characteristic change (`has_characteristic_change` = `yes_major`)",
    "minor_characteristic_change": "Minor characteristic change (`yes_minor`)",
    "class_change": "Class change (`has_class_change` true)",
    "analyst_valid": "None of these concerns (arm's-length, no flip, no major or class change)",
}


def block_review(d: dict) -> str:
    rv = d["raw"]["validation"]["review"]
    s = d["sample"]["review"]
    n_rev = d["raw"]["validation"]["rows_with_review"]
    labels_raw = ", ".join(f"{k} {n(c)}" for k, c in rv["final_label_counts"].items())
    labels_f = ", ".join(f"{k} {n(c)}" for k, c in s["final_label_counts"].items())
    cc = ", ".join(f"`{k}` {n(c)}" for k, c in rv["characteristic_change_counts"].items())
    kept_out = ", ".join(
        f"{k} {n(c)}" for k, c in s["algorithm_valid_final_outlier_labels"].items()
    )
    share_valid = s["algorithm_flagged_final_valid"] / s["algorithm_flagged"]
    ab = s["answers_by_algorithmic_flag"]
    rows = [
        [label]
        + [
            n(ab[side][g][k])
            for side in ("algorithm_valid", "algorithm_flagged")
            for k in ("sales", "final_outlier", "final_valid")
        ]
        for g, label in REVIEW_ROWS.items()
    ]
    head = ["Analyst's answer (review JSON)", "Algorithm kept: sales", "final outlier"]
    head += ["final valid", "Algorithm flagged: sales", "final outlier", "final valid"]
    by_flag = "; ".join(
        f"algorithm {'kept' if side == 'algorithm_valid' else 'flagged'}: "
        + ", ".join(f"{k} {n(c)}" for k, c in ab[side]["final_label_counts"].items())
        for side in ("algorithm_valid", "algorithm_flagged")
    )
    lines = [
        f"- Rows with a human review (`sv_review_json`): {n(n_rev)}, "
        f"all with sale year {', '.join(map(str, rv['sale_years']))} and sale dates "
        f"{rv['sale_date_min']} to {rv['sale_date_max']}: {pct(rv['share_of_year_rows'])} of that year's rows.",
        f"- Every reviewed row's `sv_outlier_reason` starts with `Review:`: "
        f"{'yes' if rv['all_reasons_start_with_review'] else 'NO'}. Final review labels (the CCAO's "
        f"rule combining the analyst's answers with the algorithm): {labels_raw}.",
        f"- `has_characteristic_change` in the review JSON: {cc}.",
        f"- The rule above reproduces the final review label on {n(rv['final_label_rule_matches'])} "
        f"of {n(n_rev)} reviewed rows; `sv_is_outlier` is true exactly when the final label is not "
        f"`Valid Sale`: {'yes' if rv['final_outlier_iff_label_not_valid'] else 'NO'}.",
        f"- After the filters: {n(s['rows_with_review'])} reviewed sales (rule reproduces "
        f"{n(s['final_label_rule_matches'])}). Of the {n(s['algorithm_flagged'])} the algorithm "
        f"flagged, {n(s['algorithm_flagged_final_valid'])} ({pct(share_valid, 0)}) carry the final "
        f"label `Valid Sale`; of the {n(s['algorithm_valid'])} it kept, "
        f"{n(s['algorithm_valid_final_outlier'])} carry an outlier label ({kept_out}). Final review "
        f"labels after the filters: {labels_f}; by algorithmic flag: {by_flag}.",
        "",
        "The analyst's answers by algorithmic flag, filtered reviewed sales (groups overlap; "
        "'final' is the CCAO's final review label):",
        "",
        table(head, rows),
    ]
    return "\n".join(lines)


def block_acs(d: dict, d25: dict) -> str:
    r = d["raw"]
    rows = []
    for y, cnt in r["acs5_data_year_by_sale_year"].items():
        for acs_year, k in sorted(cnt.items()):
            rows.append([y, acs_year, int(acs_year) - int(y), n(k)])
    off = ", ".join(f"{k}: {n(v)}" for k, v in r["acs5_data_year_minus_sale_year"].items())
    off25 = ", ".join(
        f"{k}: {n(v)}" for k, v in d25["raw"]["acs5_data_year_minus_sale_year"].items()
    )
    tv = d["extras_train_only_years"]["acs_tract_vintage_filtered"]["by_sale_year"]
    trows = [
        [
            y,
            n(v["tracts"]),
            pct(v["share_rows_tract_equals_acs_tract"]),
            pct(v["share_rows_in_a_2019_tract"]),
            pct(v["share_rows_missing_acs_income"], 2),
        ]
        for y, v in tv.items()
    ]
    return (
        table(["Sale year", "ACS data year", "Offset (years)", "Rows"], rows)
        + f"\n\nRows by offset (ACS data year minus sale year), 2026 file: {off}; missing "
        f"{n(r['acs5_data_year_missing'])}. 2025 file: {off25}.\n\n"
        + "Tract keys on the filtered 2017-2020 sales (the years before the first test year):\n\n"
        + table(
            [
                "Sale year",
                "ACS tracts",
                "Census tract = ACS tract",
                "Rows in a tract seen in 2019",
                "Rows missing ACS income",
            ],
            trows,
        )
    )


def block_ihs(d: dict) -> str:
    k = d["extras_train_only_years"]["ihs_index_area_key"]
    rows = [
        [
            f"`{name}`",
            n(c["groups"]),
            c["max_distinct_index_values"],
            pct(c["share_groups_single_value"], 2),
            pct(c["share_rows_in_multi_valued_groups"], 2),
        ]
        for name, c in k["candidates"].items()
    ]
    per_year = ", ".join(f"{y}: {v}" for y, v in k["distinct_values_per_year"].items())
    return (
        f"Distinct values of `other_ihs_avg_year_index` per sale year: {per_year}; rows missing it "
        f"({k['years_checked'][0]}-{k['years_checked'][-1]}): {n(k['rows_missing_index'])}.\n\n"
        + table(
            [
                "Candidate area key (within sale year)",
                "Year x area groups",
                "Most distinct index values in a group",
                "Groups with one value",
                "Rows in groups with more than one",
            ],
            rows,
        )
    )


def block_flag_types(d: dict) -> str:
    ft = d["extras_train_only_years"]["flag_type_counts_2017_2020_filtered"]
    names = ["valid", "a_price_only", "b_price_nonmarket", "c_price_supplementary"]
    rows = [[y] + [n(v.get(k, 0)) for k in names] for y, v in ft.items()]
    head = [
        "Sale year",
        "Validated",
        "(a) price only",
        "(b) price + non-market",
        "(c) price + supplementary only",
    ]
    return table(head, rows)


def block_file_2025(d25: dict) -> str:
    smp = d25["sample"]
    rows = [
        [y, n(v["rows"]), n(v["validated_algorithmic"])] for y, v in smp["by_sale_year"].items()
    ]
    rows.append(["**Total**", f"**{n(smp['rows'])}**", f"**{n(smp['validated_algorithmic'])}**"])
    r = d25["raw"]
    ct = r["validation"]["algorithmic_vs_final_on_unreviewed_rows"]
    agree = ct["valid_flagged"] + ct["flagged_valid"] == 0
    return (
        f"Rows {n(r['rows'])}, sales {n(r['sales'])}, sale dates {r['sale_date_min']} to "
        f"{r['sale_date_max']}, {r['townships']} townships, {r['neighborhoods']} neighborhoods; no "
        f"human-review rows; the algorithmic flag equals `sv_is_outlier` on every row: "
        f"{'yes' if agree else 'NO'}.\n\n"
        + block_cascade(d25)
        + "\n\n"
        + table(["Sale year", "Filtered sales", "Validated (algorithmic flag)"], rows)
    )


def block_geography(d: dict) -> str:
    geo = d["geography"]
    names = {"1": "City of Chicago", "2": "North suburbs", "3": "South and west suburbs"}
    rows = [
        [t, names.get(t, ""), len(towns), ", ".join(f"{nm} ({c})" for c, nm in towns)]
        for t, towns in geo["triads"].items()
    ]
    mg = [
        [g, ", ".join(f"{c} ({n(k)})" for c, k in sorted(classes.items()))]
        for g, classes in geo["modeling_groups"].items()
    ]
    return (
        table(["Triad", "Area", "Townships", "Township (code)"], rows, align="llrl")
        + "\n\nRows by modeling group and class (2026 file, before filters):\n\n"
        + table(["Modeling group", "Classes (rows)"], mg, align="ll")
    )


def block_trend() -> str:
    """Quality-adjusted vs raw-median trend (spec 6.2 asks for the raw slope here as a check)."""
    path = RESULTS_DIR / "point_metrics.json"
    if not path.exists():
        return "Written by `make point` (results/point_metrics.json does not exist yet)."
    with open(path) as f:
        pm = json.load(f)
    rows = []
    for t, by_model in pm["trend"].items():
        for m, label in (("full_a", "A"), ("full_b", "B")):
            tr = by_model.get(m)
            if tr is None:
                continue
            rows.append(
                [
                    t,
                    label,
                    tr["window_end"],
                    n(tr["rows"]),
                    f"{100 * 12 * tr['slope_quality_adjusted']:.1f}",
                    f"{100 * 12 * tr['slope_raw_median_log_price']:.1f}",
                ]
            )
    head = ["Test year", "Arm", "Fitting window ends", "Sales in the last 24 months"]
    head += ["Quality-adjusted trend", "Raw median-price trend"]
    return (
        "Log points per year (x 100, about % per year): 12 x the Theil-Sen slope of 24 monthly "
        "medians over the fitting portion's last 24 months (results/point_metrics.json, `trend`).\n\n"
        + table(head, rows, align="llrrrr")
    )


def block_acs_test_years() -> str:
    """Which ACS vintage the test sales' income quintiles come from (written by `make evaluate`)."""
    path = RESULTS_DIR / "secondary.json"
    if not path.exists():
        return "Written by `make evaluate` (results/secondary.json does not exist yet)."
    with open(path) as f:
        v = json.load(f)["income_quintile"]["vintage_share_by_year"]
    rows = [
        [y, pct(r["acs_2019"]), pct(r["other_vintage"]), pct(r["missing"], 3)] for y, r in v.items()
    ]
    return "Share of test sales:\n\n" + table(
        ["Test year", "ACS 2019 vintage", "Nearest other vintage", "Missing"], rows
    )


def block_demo() -> str:
    """What the static demo's data files hold (docs/data, written by `make demo`)."""
    cov_path, prof_path = (
        ROOT / "docs" / "data" / "coverage.json",
        ROOT / "docs" / "data" / "profiles.json",
    )
    if not (cov_path.exists() and prof_path.exists()):
        return "Written by `make demo` (docs/data does not exist yet)."
    with open(cov_path) as f:
        cov = json.load(f)
    with open(prof_path) as f:
        prof = json.load(f)
    shown = hidden = 0
    for by_period in cov["cells"].values():
        for by_grouping in by_period.values():
            for cell in by_grouping.values():
                shown += len(cell["rows"])
                hidden += cell["hidden"]
    bands = "; ".join(
        ", ".join(f"{b['key']} = {100 * b['quantile']:.0f}th percentile" for b in prof[k])
        + f" of {what}"
        for k, what in (("size_bands", "building size"), ("age_bands", "year built"))
    )
    return "\n".join(
        [
            f"- `coverage.json`: {len(cov['methods'])} methods x {len(cov['periods'])} periods "
            f"(pooled and each test year) x {len(cov['groupings'])} groupings; {n(shown)} group "
            f"rows shown and {n(hidden)} hidden because they have fewer than {n(cov['min_n'])} "
            "test sales.",
            f"- `profiles.json`: {n(len(prof['profiles']))} synthetic profiles = "
            f"{len(prof['townships'])} townships x {len(prof['size_bands'])} size bands x "
            f"{len(prof['age_bands'])} age bands ({bands}). Pool: "
            f"{prof['pool']}, {n(prof['pool_sales'])} sales, at least "
            f"{n(prof['pool_min_per_township'])} in every township. Scored with the "
            f"{prof['origin']}-origin models as sales on {prof['valuation_date']}.",
        ]
    )


def main() -> int:
    d26, d25 = load(2026), load(2025)
    with open(RESULTS_DIR / "manifest.json") as f:
        man = json.load(f)
    cfg = load_config()
    blocks = {
        "sources": block_sources(man, cfg),
        "columns": block_columns(),
        "filters_2026": block_cascade(d26),
        "raw_by_year_2026": block_raw_by_year(d26),
        "raw_facts_2026": block_raw_facts(d26),
        "filtered_by_year_2026": block_filtered_by_year(d26),
        "validation_2026": block_validation(d26),
        "review_2025": block_review(d26),
        "acs_vintage": block_acs(d26, d25),
        "ihs_index": block_ihs(d26),
        "flag_types_2017_2020": block_flag_types(d26),
        "file_2025": block_file_2025(d25),
        "geography": block_geography(d26),
        "trend": block_trend(),
        "acs_test_years": block_acs_test_years(),
        "demo": block_demo(),
    }
    text = DATA_MD.read_text()
    for name, body in blocks.items():
        pat = re.compile(
            rf"(<!-- BEGIN GENERATED: {name} -->\n)(?:.*?\n)?(<!-- END GENERATED: {name} -->)",
            re.DOTALL,
        )
        if not pat.search(text):
            print(f"DATA.md has no block named {name}", file=sys.stderr)
            return 1
        text = pat.sub(lambda m, b=body: m.group(1) + b + "\n" + m.group(2), text)
    DATA_MD.write_text(text)
    print(f"DATA.md: filled {len(blocks)} generated blocks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
