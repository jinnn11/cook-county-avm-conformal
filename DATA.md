# Data

This file documents where the data come from, what the project reads and never reads, every
filter with its row counts, the data contract the tests enforce, and the domain terms used in the
repo. Tables between `BEGIN GENERATED` and `END GENERATED` markers are written by
`scripts/make_data_md.py` from `results/data_2026.json`, `results/data_2025.json` and
`results/manifest.json` (run by `make data`); the hand-written prose holds no counts.

Apart from section 13, which compares the point models' trend estimate with the raw
median-price trend, nothing in this file is a model result.
It holds data facts only: row and sale counts, flag
counts and shares, price percentiles and yearly medians, schema facts, the ACS data years, and the
2025 review answers and labels. No model is fitted and no prediction, residual, interval or
coverage is computed for any year. PREREGISTRATION.md, Amendment 1, lists which of these facts
about the test years 2021-2025 were known when the hypotheses were registered.

## 1. Sources and version pins

The Cook County Assessor's Office (CCAO) publishes the training data of its residential LightGBM
model in a public S3 bucket. The project uses the final model run for assessment year 2026 as the
primary file and the assessment-year 2025 file for the optional robustness check R7 (not run, see
RESULTS.md) and for R9's check of how the price index was revised between the two files. The S3 paths
are copied from the download list in the
[model-res-avm README](https://github.com/ccao-data/model-res-avm); the bucket does not allow
listing, and an earlier 2026 run listed there (`run_id=2026-02-11-recursing-rob`) is not used.

<!-- BEGIN GENERATED: sources -->
| Assessment year | Role | S3 key | Bytes | ETag | versionId | Last modified | Rows x columns | Columns read |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: |
| 2026 | primary | `models/inputs/res/2026/run_id=2026-07-30-ecstatic-carly/training_data.parquet` | 200,667,891 | `"50cba9805fac8f76290ce401a610c43f-12"` | `8fg2WipdMtVuMg1Ewh9UcOHLVWf9L4zK` | Tue, 04 Aug 2026 17:30:54 GMT | 405,195 x 203 | 163 |
| 2025 | robustness R7 (optional) | `models/inputs/res/2025/training_data.parquet` | 205,524,817 | `"c62a225b78016e1de8124ca61188eeac-12"` | `HzamrxgpFKJk0OQQTs23PM00VaRpekGR` | Thu, 20 Feb 2025 17:27:22 GMT | 413,289 x 201 | 161 |

The HEAD checks before and after the last fetch matched every pin.
<!-- END GENERATED: sources -->

pyarrow's S3 reader cannot ask for a specific object version, so `scripts/01_fetch.py` sends an
HTTPS HEAD request before the read and again after it and compares `ETag`, `Content-Length` and
`x-amz-version-id` with the pins in `configs/default.yaml`. Any difference aborts the fetch.
`--allow-new-version` fetches anyway, records the new pins in `results/manifest.json` and re-runs
the contract tests, which then show what changed. If the CCAO removes or replaces the file, the
pins detect it, but the raw data cannot be redistributed, so the pipeline would no longer be
reproducible from scratch.

## 2. What is read, and privacy

The full file holds buyer and seller names, property addresses, parcel numbers (PINs) and deed
document numbers. The project handles them as follows; the list after the bullets says which
parts the tests check.

- **Column-selective read.** Only the whitelisted features, the target and sale date, two ID
  columns, the sale-validation columns, the filter columns, the ACS columns and a few audit
  columns are requested from S3 (`configs/features.yaml`, `read_for`). The column data of names,
  addresses, `meta_pin10` and `meta_tieback_key_pin` is never requested. Only the file footer,
  which every Parquet reader must fetch, passes through memory: it carries min/max statistics for
  every column, these included, and the project never accesses or writes them
  (`configs/upstream_schema_*.json` store column names and types only).
- **Hashing.** `meta_pin` and `meta_sale_document_num` are replaced at once by salted SHA-256
  integer IDs (`pin_id`, `doc_id`), used only for grouping. The salt lives in the git-ignored
  `.salt` file; the raw IDs are dropped before anything is written.
- **Salt-free split keys.** At the same moment the fetch stores `pin_bucket` and `doc_bucket`:
  14-bit buckets of SHA-256 over a fixed public key and the raw ID. Every bucket holds several
  homes (section 4 gives the range), so a bucket is not an identifier. Random splits use them
  (`avmcp.splits`), so they come out the same on every clone, whatever its salt. They stay in
  `data/interim` with the hashes.
- **No row-level output.** Interim tables stay in the git-ignored `data/` directory. `results/`
  and the demo hold aggregates only; the demo will use synthetic "typical homes".
- **Assessed values are never requested** (leakage, see below).

What the tests check:

- `tests/test_features.py`: the read list holds no never-read column, and every upstream column
  is classified exactly once.
- `tests/test_privacy.py`: no interim table holds a name, address or raw-ID column; no git-tracked
  text file (except `uv.lock`) and no file under `results/`, `figures/` or `docs/` holds a
  PIN-shaped number (10 or 14 digits, also written as a float or with dashes) or uses an ID or
  split-key column as a JSON key; no row-level file type (Parquet, CSV, TSV, pickle, NumPy, Arrow,
  Feather) exists outside `data/`; no JSON list in `results/` or `docs/` has more than 1,000
  entries; `data/` and `.salt` are git-ignored.
- Not checkable by a test: that a figure or an aggregate never singles out one sale. Every
  value comes from public records, and the minimum group sizes are reliability rules, not privacy
  ones: the demo and the worst-group readouts skip groups with fewer than 300 test sales, and the
  results files give coverage and miss shares only for cells with at least 30 sales (smaller cells
  show only their count).

Column classification (every upstream column is classified exactly once; a new, unclassified
upstream column stops the fetch):

<!-- BEGIN GENERATED: columns -->
| Columns | Count |
| --- | ---: |
| Model features (whitelist) | 113 |
| of which categorical (string or dictionary upstream) | 34 |
| of which numeric or boolean | 79 |
| Target and sale date | 2 |
| Excluded, with a reason (configs/features.yaml) | 88 |
| Upstream columns in the 2026 file | 203 |
| Upstream columns in the 2025 file | 201 |

Excluded groups:

| Group | Columns | Reason |
| --- | ---: | --- |
| `personal` | 6 | Personal data (names, addresses); never requested from S3 |
| `identifiers` | 4 | Identifiers; meta_pin and meta_sale_document_num are read and replaced by salted hashes at once (grouping only); the others are never requested from S3 |
| `assessed_values` | 15 | Assessed values, which may themselves be informed by the sale (leakage); never requested from S3 |
| `sale_year_price_index` | 1 | Price index for the sale year (look-ahead); a one-year-lagged version is allowed only in robustness R9 |
| `acs` | 22 | ACS 5-year data joined by sale year (look-ahead for 2017-2023 sales, lagged 1-2 years for 2024-2025 sales); used only for fixed-vintage income groups and robustness R11 |
| `recent_renovation` | 1 | Renovated within 3 years of the data year, so its timing relative to the sale is unknown; a post-purchase flip signal |
| `condition_code` | 1 | Assessor-coded condition/desirability; can be revised after a sale or an appeal, which would leak into the low-price tier |
| `duplicates` | 3 | Duplicates of meta_class, meta_township_code and meta_triad_code |
| `size_thresholds` | 2 | Redundant with the kept ind_land_gte_95_percentile and ind_bldg_gte_95_percentile flags, which encode each home's position against these thresholds (the flags share the thresholds' unknown computation window, a mild look-ahead noted in the README limitations) |
| `tax_and_census_ids` | 8 | Tax-district, subdivision and census identifiers; little beyond the location features and high-cardinality IDs invite memorizing small groups (tract geoid kept for grouping only) |
| `card_and_proration` | 6 | Used by the filters; constant or near-constant afterwards (meta_pin_num_landlines carries the multi-land information) |
| `owner_status` | 3 | Owner or exemption status can change after the sale |
| `tax_bill` | 2 | Functions of the assessed value |
| `sale_process` | 2 | Attributes of the sale process, or of unclear timing |
| `sale_validation` | 7 | Outputs of sale validation; used only to define samples |
| `redundant_time` | 5 | Redundant with time_sale_day (both census data-year columns are listed by name) |
<!-- END GENERATED: columns -->

Why the main exclusions matter for this project:

- **ACS columns** are joined by sale year, but each ACS 5-year release comes out about a year after
  its final data year, so for most sales they hold data that was not yet public at the time of
  sale, and the size of that look-ahead differs by test year (section 7). They define fixed-vintage
  income groups and return only in robustness R11.
- **`char_recent_renovation` and `meta_cdu`** can be updated after a sale or an appeal; both could
  leak exactly into the low-price tier the project studies.
- **`other_ihs_avg_year_index`** is the price index of the sale year itself (look-ahead); a
  one-year-lagged version is allowed only in robustness R9.
- **Assessed values, tax bills and owner-exemption status** can be informed by the sale or change
  after it.

## 3. Filters, with row counts (2026 file)

<!-- BEGIN GENERATED: filters_2026 -->
| Step | Rule | Rows dropped | Rows left |
| --- | --- | ---: | ---: |
| start | all rows in the file | 0 | 405,195 |
| flt_class | drop classes with fewer than 1,000 rows: 218, 219 | 8 | 405,187 |
| flt_multicard_known | drop rows with a missing multi-card flag | 3 | 405,184 |
| flt_single_card | drop multi-card rows (ind_pin_is_multicard == True) | 7,245 | 397,939 |
| flt_prorated_known | drop rows with a missing proration flag | 0 | 397,939 |
| flt_not_prorated | drop prorated rows (ind_pin_is_prorated == True) | 755 | 397,184 |
| assertion | each hashed document ID appears once in the filtered sample | 0 | 397,184 |
| validation flag | validated = no price reason in sv_outlier_reason1-3 (algorithmic flag) | 24,405 | 372,779 |
<!-- END GENERATED: filters_2026 -->

1. **Small classes.** Classes with fewer than 1,000 rows in the file are dropped. On the pinned
   file this removes the two bed-and-breakfast classes (218 and 219, modeling group `BB`).
2. **Single-card, non-prorated parcels.** Rows are building cards, not sales: a multi-card parcel
   has one row per card, and each card row repeats the parcel's full sale price (section 4), so a
   per-card row would pair one building with the price of all of them. Prorated rows are the
   reverse case: a building that spans several parcels, which the CCAO values as a share per
   parcel (`meta_tieback_proration_rate`; model-res-avm README, "Handle prorated PINs"), so a sale
   price does not map cleanly to one parcel. Rows with a missing multi-card flag, multi-card rows
   and prorated rows are dropped, so each remaining row is one sale of one building on one parcel.
3. **An assertion, not a filter.** After step 2 every hashed document ID appears once; duplicate
   document numbers occur only on multi-card rows.
4. **Validation flag.** Training and calibration use validated sales only (algorithmic flag = 0),
   as the CCAO does. Test evaluation is reported on validated sales (primary) and on all filtered
   sales (robustness R1, hypothesis H3). The final `sv_is_outlier`, which includes the 2025 human
   review, is a 2025-only sensitivity check (R12).

## 4. Data contract (2026 file)

`tests/test_contract.py` asserts the values in this section against numbers typed into the
test by hand and checked against the file on 2026-12-09; it does not read them back from
`results/`.

### Before the filters

<!-- BEGIN GENERATED: raw_by_year_2026 -->
| Sale year | Rows | Flagged by `sv_is_outlier` | Median price |
| --- | ---: | ---: | ---: |
| 2017 | 48,840 | 6.2% | $234,000 |
| 2018 | 49,252 | 6.3% | $239,000 |
| 2019 | 47,452 | 6.4% | $249,000 |
| 2020 | 48,797 | 5.6% | $275,000 |
| 2021 | 50,368 | 5.8% | $310,000 |
| 2022 | 47,373 | 6.5% | $319,300 |
| 2023 | 38,566 | 6.2% | $320,000 |
| 2024 | 36,627 | 5.7% | $350,000 |
| 2025 | 37,920 | 6.8% | $370,000 |
| **All** | **405,195** |  |  |
<!-- END GENERATED: raw_by_year_2026 -->

<!-- BEGIN GENERATED: raw_facts_2026 -->
- Rows 405,195; distinct sale documents (sales) 400,935; rows without a document number 0.
- Sale dates 2017-01-01 to 2025-12-31; 38 townships; 848 neighborhoods (`meta_nbhd_code`).
- Multi-card rows 7,245, belonging to 2,985 sale documents; rows with a missing multi-card flag 3; rows whose document number repeats 7,245, all of them multi-card: yes.
- Multi-card documents with more than one sale price across their rows: 0 (every card row repeats the full price); spanning more than one PIN: 0; with one row per card (`meta_pin_num_cards`): 2,985 of 2,985.
- Salt-free split buckets (`pin_bucket`): 318,541 distinct PINs in 16,384 buckets, 4 to 40 PINs per bucket (median 19).
- Prorated rows 812: `meta_tieback_proration_rate` below 1 on 778 and equal to 1 on 34; also multi-card 57; rows not flagged as prorated with a rate below 1: 0.
- Price: minimum $10,001, 1st percentile $25,100, median $290,000, 99th percentile $1,865,000, maximum $32,500,000.
- Classes with fewer than 1,000 rows: 218 (7 rows, modeling group BB), 219 (1 row, modeling group BB).
- `meta_year` equals the sale year on 405,195 of 405,195 rows.

Rows by property class:

| Class | Rows |
| --- | ---: |
| 202 | 41,473 |
| 203 | 122,538 |
| 204 | 17,711 |
| 205 | 28,961 |
| 206 | 13,562 |
| 207 | 9,618 |
| 208 | 4,487 |
| 209 | 2,171 |
| 210 | 5,601 |
| 211 | 58,899 |
| 212 | 3,650 |
| 218 | 7 |
| 219 | 1 |
| 234 | 33,402 |
| 278 | 33,988 |
| 295 | 29,126 |
<!-- END GENERATED: raw_facts_2026 -->

### After the filters

<!-- BEGIN GENERATED: filtered_by_year_2026 -->
| Sale year | Filtered sales | Validated (algorithmic flag) | Validated (final flag) | Flagged (algorithmic) |
| --- | ---: | ---: | ---: | ---: |
| 2017 | 47,533 | 44,517 | 44,517 | 6.3% |
| 2018 | 48,358 | 45,262 | 45,262 | 6.4% |
| 2019 | 46,526 | 43,521 | 43,521 | 6.5% |
| 2020 | 47,945 | 45,241 | 45,241 | 5.6% |
| 2021 | 49,497 | 46,579 | 46,579 | 5.9% |
| 2022 | 46,519 | 43,460 | 43,460 | 6.6% |
| 2023 | 37,834 | 35,444 | 35,444 | 6.3% |
| 2024 | 36,019 | 33,957 | 33,957 | 5.7% |
| 2025 | 36,953 | 34,798 | 34,399 | 5.8% |
| **Total** | **397,184** | **372,779** | **372,380** |  |

Test years 2021-2025: 206,822 filtered sales, 194,238 validated under the algorithmic flag. Filtered rows with no sale-validation run (`sv_run_id` missing): 13; they carry no reason and count as validated.
<!-- END GENERATED: filtered_by_year_2026 -->

## 5. Sale validation and the algorithmic flag

The CCAO's sale-validation pipeline ([model-sales-val](https://github.com/ccao-data/model-sales-val))
compares each sale's price with its peer group and attaches up to three reasons
(`sv_outlier_reason1-3`). Its README states that `sv_is_outlier` is true only if a price outlier
reason is assigned; the other reasons are supplementary. So the project defines the
**algorithmic flag** as "any price reason in `sv_outlier_reason1-3`" (`configs/default.yaml`,
`validation_flag.price_reasons`). It is defined the same way in every sale year, which the final
flag is not (section 6). A reason string outside the configured lists stops the fetch.

<!-- BEGIN GENERATED: validation_2026 -->
| Reason string | Kind | Rows carrying it (all 2026 rows) |
| --- | --- | ---: |
| `Non-person sale` | supplementary (H3 group c) | 167,103 |
| `Statistical Anomaly` | supplementary (H3 group c) | 69,274 |
| `Short-term owner` | non-market (H3 group b) | 29,299 |
| `PTAX-203 Exclusion` | non-market (H3 group b) | 24,614 |
| `Low price per square foot` | price | 13,498 |
| `Low price` | price | 13,063 |
| `High price` | price | 5,234 |
| `High price per square foot` | price | 4,625 |
| `Family Sale` | non-market (H3 group b) | 3,225 |
| `Price swing / Home flip` | non-market (H3 group b) | 70 |
| `Raw price threshold` | price | 4 |

Algorithmic flag against the published `sv_is_outlier`, on every row without a human review:

|  | sv_is_outlier = False | sv_is_outlier = True |
| --- | ---: | ---: |
| algorithmic flag = False | 375,337 | 0 |
| algorithmic flag = True | 0 | 23,590 |

Rows with no sale-validation run (`sv_run_id` missing): 7,249, of which single-card 13; flagged among them: 0.
<!-- END GENERATED: validation_2026 -->

Because a flag needs a price deviation, scoring intervals on validated sales only removes, by
construction, many of the sales an interval would miss. H3 therefore splits flagged sales into
(a) price reasons only, (b) a price reason plus a non-market reason (PTAX-203 exclusion, family
sale, short-term owner, or home flip) and (c) a price reason plus only "Non-person sale" or
"Statistical Anomaly". Group sizes on the filtered sales of the training-only years:

<!-- BEGIN GENERATED: flag_types_2017_2020 -->
| Sale year | Validated | (a) price only | (b) price + non-market | (c) price + supplementary only |
| --- | ---: | ---: | ---: | ---: |
| 2017 | 44,517 | 651 | 1,368 | 997 |
| 2018 | 45,262 | 679 | 1,220 | 1,197 |
| 2019 | 43,521 | 644 | 1,139 | 1,222 |
| 2020 | 45,241 | 609 | 811 | 1,284 |
<!-- END GENERATED: flag_types_2017_2020 -->

## 6. The 2025 validation-regime change (human review)

For assessment year 2026 the CCAO added analyst hand-review to sale validation; the
model-res-avm README's assessment-year-2026 changelog says analyst decisions now supersede
conflicting algorithmic outcomes. The review fields exist only in the 2026 file and only for sales
in 2025. Each reviewed sale carries two things:

- **the analyst's answers** in `sv_review_json`: `is_arms_length`, `is_flip`,
  `has_characteristic_change` (`no`, `yes_minor` or `yes_major`) and `has_class_change`;
- **the final review label** in `sv_outlier_reason` (`Review: <label>`), with the final
  `sv_is_outlier`: the result of the CCAO's rule combining the analyst's answers with the
  algorithm.

On the pinned file that rule is asymmetric. It reproduces the final label on every reviewed row
(counts in the block below; `avmcp.data.final_label_rule`, asserted in `tests/test_contract.py`):

1. A major characteristic change or a class change makes the sale an outlier, labelled
   `Major Characteristic Change`, whatever the algorithm said. So it overrides an
   algorithm-valid result.
2. If the algorithm flagged the price, the answers decide: a flip gives `Flip`, a sale that is not
   arm's-length gives `Non-Arms-Length`, and any other sale is cleared as `Valid Sale`. So an
   analyst's "valid" overrides an algorithm flag.
3. If the algorithm kept the sale, it stays `Valid Sale` even when the analyst answered that it
   was not arm's-length or was a flip. Those two answers count only when the algorithm also
   flagged the price.

This is close to the README's description of sale validation, which says the only sales excluded
because of analyst review are homes whose square footage or age an analyst finds significantly
wrong in the CCAO's data; in the file, a class change also excludes a sale.

<!-- BEGIN GENERATED: review_2025 -->
- Rows with a human review (`sv_review_json`): 6,268, all with sale year 2025 and sale dates 2025-01-01 to 2025-10-23: 16.5% of that year's rows.
- Every reviewed row's `sv_outlier_reason` starts with `Review:`: yes. Final review labels (the CCAO's rule combining the analyst's answers with the algorithm): Valid Sale 4,958, Major Characteristic Change 743, Non-Arms-Length 508, Flip 59.
- `has_characteristic_change` in the review JSON: `no` 4,029, `yes_minor` 1,749, `yes_major` 490.
- The rule above reproduces the final review label on 6,268 of 6,268 reviewed rows; `sv_is_outlier` is true exactly when the final label is not `Valid Sale`: yes.
- After the filters: 6,249 reviewed sales (rule reproduces 6,249). Of the 907 the algorithm flagged, 188 (21%) carry the final label `Valid Sale`; of the 5,342 it kept, 587 carry an outlier label (Major Characteristic Change 587). Final review labels after the filters: Valid Sale 4,943, Major Characteristic Change 740, Non-Arms-Length 507, Flip 59; by algorithmic flag: algorithm kept: Valid Sale 4,755, Major Characteristic Change 587; algorithm flagged: Non-Arms-Length 507, Valid Sale 188, Major Characteristic Change 153, Flip 59.

The analyst's answers by algorithmic flag, filtered reviewed sales (groups overlap; 'final' is the CCAO's final review label):

| Analyst's answer (review JSON) | Algorithm kept: sales | final outlier | final valid | Algorithm flagged: sales | final outlier | final valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All reviewed sales | 5,342 | 587 | 4,755 | 907 | 719 | 188 |
| Not arm's-length (`is_arms_length` false) | 1,132 | 115 | 1,017 | 561 | 561 | 0 |
| Flip (`is_flip` true) | 431 | 114 | 317 | 109 | 109 | 0 |
| Not arm's-length, or flip | 1,480 | 209 | 1,271 | 659 | 659 | 0 |
| Major characteristic change (`has_characteristic_change` = `yes_major`) | 392 | 392 | 0 | 97 | 97 | 0 |
| Minor characteristic change (`yes_minor`) | 1,549 | 113 | 1,436 | 196 | 105 | 91 |
| Class change (`has_class_change` true) | 287 | 287 | 0 | 98 | 98 | 0 |
| None of these concerns (arm's-length, no flip, no major or class change) | 3,484 | 0 | 3,484 | 188 | 0 | 188 |
<!-- END GENERATED: review_2025 -->

The reviewed sales are not a random sample, so these shares do not generalize to other sales.
The review shows that the price filter errs in both directions. It flags sales the analyst judged
to be arm's-length, ordinary sales. And it keeps sales the review rejected: every algorithm-kept
sale with an outlier label was rejected for a major characteristic or class change, and the
algorithm also keeps sales the analyst judged not arm's-length or a flip, which the final label
still calls `Valid Sale` (table above).

So the 2025 human-review cross-check (a secondary readout) groups sales by the analyst's answers,
not by the final label: `avmcp.data.analyst_review_groups`, fixed before any model in
PREREGISTRATION.md, Amendment 1. `avmcp.data.final_review_label` returns the final label and is
used only to report it. The primary flag stays algorithmic in every year; 2025 is also reported
under the final flag (R12).

## 7. ACS vintage: look-ahead that differs by test year

<!-- BEGIN GENERATED: acs_vintage -->
| Sale year | ACS data year | Offset (years) | Rows |
| --- | ---: | ---: | ---: |
| 2017 | 2017 | 0 | 48,836 |
| 2018 | 2018 | 0 | 49,250 |
| 2019 | 2019 | 0 | 47,452 |
| 2020 | 2020 | 0 | 48,797 |
| 2021 | 2021 | 0 | 50,368 |
| 2022 | 2022 | 0 | 47,373 |
| 2023 | 2023 | 0 | 38,566 |
| 2024 | 2023 | -1 | 36,626 |
| 2025 | 2023 | -2 | 37,920 |

Rows by offset (ACS data year minus sale year), 2026 file: -2: 37,920, -1: 36,626, 0: 330,642; missing 7. 2025 file: -1: 34,480, 0: 378,796.

Tract keys on the filtered 2017-2020 sales (the years before the first test year):

| Sale year | ACS tracts | Census tract = ACS tract | Rows in a tract seen in 2019 | Rows missing ACS income |
| --- | ---: | ---: | ---: | ---: |
| 2017 | 1,271 | 100.0% | 100.0% | 0.00% |
| 2018 | 1,272 | 100.0% | 99.9% | 0.00% |
| 2019 | 1,269 | 100.0% | 100.0% | 0.00% |
| 2020 | 1,282 | 100.0% | 96.0% | 0.23% |
<!-- END GENERATED: acs_vintage -->

The ACS data year equals the sale year for 2017-2023 sales and stops at 2023 for later sales, so
the joined values are look-ahead for most sales and lagged by one to two years for 2024-2025
sales. Kept as features, they would leak future neighborhood data into some test years and not
others, which could fake year-to-year coverage changes. Income quintiles therefore use one fixed
vintage (ACS 5-year 2019, read from the 2019 rows of each tract, with the nearest available vintage
for tracts without a 2019 sale). The 2020 census redrew some tract boundaries; the table above
shows how many 2020 sales fall in a tract that also appears in 2019. For the test years, the
income groups (built by `make evaluate`, `results/secondary.json`) record where each sale's tract
income comes from: the 2019 vintage, the nearest other vintage of the tract, or nothing.

<!-- BEGIN GENERATED: acs_test_years -->
Share of test sales:

| Test year | ACS 2019 vintage | Nearest other vintage | Missing |
| --- | ---: | ---: | ---: |
| 2021 | 96.4% | 3.6% | 0.000% |
| 2022 | 96.5% | 3.5% | 0.000% |
| 2023 | 96.4% | 3.6% | 0.000% |
| 2024 | 96.6% | 3.4% | 0.003% |
| 2025 | 96.3% | 3.7% | 0.000% |
<!-- END GENERATED: acs_test_years -->

## 8. The IHS price index and its area key (optional R9)

`other_ihs_avg_year_index` comes from the DePaul Institute for Housing Studies (IHS) Cook County
House Price Index. R9 needs a one-year-lagged version, so the data step checked which area the index is
defined on, using 2017-2020 rows only:

<!-- BEGIN GENERATED: ihs_index -->
Distinct values of `other_ihs_avg_year_index` per sale year: 2017: 35, 2018: 35, 2019: 35, 2020: 35; rows missing it (2017-2020): 608.

| Candidate area key (within sale year) | Year x area groups | Most distinct index values in a group | Groups with one value | Rows in groups with more than one |
| --- | ---: | ---: | ---: | ---: |
| `loc_census_tract_geoid` | 5,026 | 2 | 99.98% | 0.02% |
| `meta_nbhd_code` | 3,348 | 3 | 92.08% | 18.79% |
| `loc_census_puma_geoid` | 132 | 3 | 47.73% | 52.74% |
| `meta_township_code` | 152 | 7 | 63.82% | 57.42% |
| `loc_tax_municipality_name` | 508 | 20 | 66.54% | 69.39% |
<!-- END GENERATED: ihs_index -->

Within a sale year the census tract almost determines the index value, while PUMA, township and
neighborhood do not, so the index areas nest census tracts. R9 (run after the must-have checks) therefore keys the
lookup on (tract, sale year) and takes the previous year's value for the same tract, from the
2026 file only. Where a tract has no rows in the previous year (mostly 2020 sales, when many tract
IDs are new), it takes the median over the nearest previous-year sales instead; the first sale
year has no previous year in the file and no value. The two files' index values differ for the
same tract and year, so the series was revised between releases; RESULTS.md (R9) gives the sizes.

## 9. The 2025-vintage file (optional robustness R7, not run)

The assessment-year 2025 file has no `sv_outlier_reason` and no review fields, so it uses the
same algorithmic flag; its sale validation comes from an earlier run, so its counts differ
slightly from the 2026 file for the same sale years.

<!-- BEGIN GENERATED: file_2025 -->
Rows 413,289, sales 409,034, sale dates 2016-01-01 to 2024-12-27, 38 townships, 848 neighborhoods; no human-review rows; the algorithmic flag equals `sv_is_outlier` on every row: yes.

| Step | Rule | Rows dropped | Rows left |
| --- | --- | ---: | ---: |
| start | all rows in the file | 0 | 413,289 |
| flt_class | drop classes with fewer than 1,000 rows: 218, 219 | 7 | 413,282 |
| flt_multicard_known | drop rows with a missing multi-card flag | 3 | 413,279 |
| flt_single_card | drop multi-card rows (ind_pin_is_multicard == True) | 7,195 | 406,084 |
| flt_prorated_known | drop rows with a missing proration flag | 0 | 406,084 |
| flt_not_prorated | drop prorated rows (ind_pin_is_prorated == True) | 773 | 405,311 |
| assertion | each hashed document ID appears once in the filtered sample | 0 | 405,311 |
| validation flag | validated = no price reason in sv_outlier_reason1-3 (algorithmic flag) | 24,232 | 381,079 |

| Sale year | Filtered sales | Validated (algorithmic flag) |
| --- | ---: | ---: |
| 2016 | 47,228 | 44,240 |
| 2017 | 47,530 | 44,674 |
| 2018 | 48,356 | 45,414 |
| 2019 | 46,524 | 43,652 |
| 2020 | 47,941 | 45,329 |
| 2021 | 49,490 | 46,663 |
| 2022 | 46,509 | 43,573 |
| 2023 | 37,816 | 35,471 |
| 2024 | 33,917 | 32,063 |
| **Total** | **405,311** | **381,079** |
<!-- END GENERATED: file_2025 -->

## 10. License and attribution

No explicit data license is stated: the S3 files carry none, the model-res-avm README states none
for the data, and the county portal's "Assessor - Parcel Sales" dataset (`wvhk-k5uv`) has an
empty license field with attribution to the Cook County Assessor's Office. The files are public
records that the CCAO invites the public to download. This repo therefore never republishes
records: it ships its own code (MIT), aggregate metrics and figures, with attribution to the CCAO.
The CCAO's code is AGPL-3; none of it is copied here, and anything needed is re-implemented and
cited.

Two inputs inside the CCAO file come from other publishers and are credited to them: the
tract-level American Community Survey 5-year estimates (U.S. Census Bureau; section 7) and the Cook
County House Price Index (DePaul Institute for Housing Studies; section 8).

## 11. Glossary

**Geography and property types**

<!-- BEGIN GENERATED: geography -->
| Triad | Area | Townships | Township (code) |
| --- | --- | ---: | --- |
| 1 | City of Chicago | 8 | Hyde Park (70), Jefferson (71), Lake (72), Lake View (73), North Chicago (74), Rogers Park (75), South Chicago (76), West Chicago (77) |
| 2 | North suburbs | 13 | Barrington (10), Elk Grove (16), Evanston (17), Hanover (18), Leyden (20), Maine (22), New Trier (23), Niles (24), Northfield (25), Norwood Park (26), Palatine (29), Schaumburg (35), Wheeling (38) |
| 3 | South and west suburbs | 17 | Berwyn (11), Bloom (12), Bremen (13), Calumet (14), Cicero (15), Lemont (19), Lyons (21), Oak Park (27), Orland (28), Palos (30), Proviso (31), Rich (32), River Forest (33), Riverside (34), Stickney (36), Thornton (37), Worth (39) |

Rows by modeling group and class (2026 file, before filters):

| Modeling group | Classes (rows) |
| --- | --- |
| BB | 218 (7), 219 (1) |
| MF | 203 (8), 204 (3), 205 (24), 206 (72), 210 (3), 211 (58,876), 212 (3,650), 278 (4) |
| SF | 202 (41,473), 203 (122,530), 204 (17,708), 205 (28,937), 206 (13,490), 207 (9,618), 208 (4,487), 209 (2,171), 210 (5,598), 211 (23), 234 (33,402), 278 (33,984), 295 (29,126) |
<!-- END GENERATED: geography -->

- **PIN.** Property index number, the parcel ID. Here only as a salted hash (`pin_id`).
- **Card.** One building on a parcel. A multi-card parcel has several buildings and one row per
  card in the training data; every card row repeats the parcel's full sale price.
- **Proration.** One building that spans several parcels; the CCAO values each parcel as a share
  of the building (`meta_tieback_proration_rate`), and `ind_pin_is_prorated` marks such rows. The
  reverse of a multi-card parcel (one parcel, several buildings).
- **Township.** The CCAO's assessment geography; every township lies in one triad.
- **Triad.** Cook County is reassessed in three parts, one each year on a three-year cycle: the
  City of Chicago, the north suburbs and the south and west suburbs.
- **Neighborhood (`meta_nbhd_code`).** The CCAO's assessment neighborhood: a five-digit code whose
  first two digits are the township code.
- **Modeling group (`meta_modeling_group`).** The CCAO's grouping of classes. In this file `SF`
  holds the single-family and townhome classes, `MF` mostly classes 211 and 212, and `BB` the
  bed-and-breakfast classes 218 and 219 (table above).
- **Class codes** (CCAO, "Definitions for the Codes for Classification of Real Property"):

| Class | Definition |
|---|---|
| 202 | One-story residence, any age, up to 999 sq ft |
| 203 | One-story residence, any age, 1,000 to 1,800 sq ft |
| 204 | One-story residence, any age, 1,801 sq ft and over |
| 205 | Two-or-more-story residence, over 62 years of age, up to 2,200 sq ft |
| 206 | Two-or-more-story residence, over 62 years of age, 2,201 to 4,999 sq ft |
| 207 | Two-or-more-story residence, up to 62 years of age, up to 2,000 sq ft |
| 208 | Two-or-more-story residence, up to 62 years of age, 3,801 to 4,999 sq ft |
| 209 | Two-or-more-story residence, any age, 5,000 sq ft and over |
| 210 | Old-style row house (town home), over 62 years of age |
| 211 | Apartment building with 2 to 6 units, any age |
| 212 | Mixed-use commercial/residential building, 6 units or fewer, under 20,000 sq ft |
| 218, 219 | Licensed bed and breakfast with six or fewer rentable units (218: one unit owner-occupied with a homeowner exemption; 219: none owner-occupied). Dropped by filter 1 |
| 234 | Split-level residence with a lower level below grade, all ages and sizes |
| 278 | Two-or-more-story residence, up to 62 years of age, 2,001 to 3,800 sq ft |
| 295 | Individually owned townhome or row house, up to 62 years of age |

The class-group comparison (R8) sets single-family and townhome classes (202-210, 234, 278, 295)
against small multi-unit buildings (211, 212).

**Sale validation**

- **Arm's-length sale.** A sale between unrelated, willing parties on market terms; the sales an
  assessment model should learn from.
- **Algorithmic flag.** This project's validation flag: any price reason in
  `sv_outlier_reason1-3`. The price reasons are a low or high price, or price per square foot,
  relative to the sale's peer group, and `Raw price threshold` (a price above a manually set
  ceiling).
- **Validated sale.** A sale without the algorithmic flag.
- The supplementary reasons, as the model-sales-val README defines them:
  - **PTAX-203 Exclusion.** Answers on the Illinois Real Estate Transfer Declaration (form
    PTAX-203, filed with most transfers) indicate the sale should be excluded.
  - **Family Sale.** The buyer's and seller's last names match.
  - **Short-term owner.** Too few days since the property's previous transaction.
  - **Price swing / Home flip.** A large price swing together with a short-term owner.
  - **Non-person sale.** A keyword suggests a non-person party (for example a bank, a real-estate
    firm or a builder).
  - **Statistical Anomaly.** Flagged by an unsupervised isolation-forest model.

**Ratio-study statistics** (ratio = predicted value / sale price). The project cites the IAAO
*Standard on Ratio Studies* approved in September 2026, which replaced the 2013 edition (see
[docs/prior_work.md](docs/prior_work.md)); the thresholds below are from the 2026 edition.

- **COD, coefficient of dispersion.** 100 x the mean absolute deviation of ratios from the median
  ratio, divided by the median ratio: horizontal uniformity. The 2026 standard's general range for
  improved residential property is 5.0 to 15.0 (4.0 to 10.0 for newer or more homogeneous areas).
- **PRD, price-related differential.** Mean ratio divided by the sale-weighted mean ratio
  (total predicted value over total sale price). Above 1 suggests regressivity; 0.98 to 1.03 is the
  acceptable range, and the 2026 standard says this is the last edition to accept it.
- **PRB, price-related bias.** The percentage change in ratios when value doubles, from a
  regression of ratio deviations on the log2 of a market-value proxy. Below 0 suggests
  regressivity; -0.05 to 0.05 is the acceptable range.
- **VEI, vertical equity indicator.** New in the 2026 standard and its preferred vertical-equity
  measure: it compares the median ratios of the lowest and highest value groups of a market-value
  proxy; -10% to 10% is acceptable.
- **MKI, modified Kakwani index.** A Gini-based vertical-equity index that the CCAO reports
  alongside COD, PRD and PRB.
- **Regressivity.** Lower-priced homes assessed at higher ratios than higher-priced homes, so their
  owners pay a larger share of the tax burden.

**Other terms**

- **AVM.** Automated valuation model: a model that estimates a property's market value.
- **ACS 5-year estimates.** American Community Survey estimates pooled over five years and labelled
  by the final year; published about a year after that year.
- **IHS index.** The DePaul Institute for Housing Studies Cook County House Price Index.
- **Predicted-price decile.** The project's price tiers: deciles of one reference prediction, with
  cut points set on calibration data, so a home's tier is known before it sells.
- **Coverage.** The share of sales whose log price falls inside the interval.

## 12. Prior work

The novelty search (conformal prediction with Cook County, assessors, AVMs, property
tax and house prices; equalized coverage with housing; Mondrian conformal with house prices; and
the CCAO's GitHub issues), the IAAO edition check and the Federal Register check for the AVM rule
are written up with sources in [docs/prior_work.md](docs/prior_work.md). The repo never claims to
be first.

## 13. Market trend: quality-adjusted index vs raw median price

Trees cannot extrapolate the sale date, so every forward prediction freezes `time_sale_day` at the
end of the model's fitting window and adds a trend correction (PREREGISTRATION.md section 2.3). The
correction's slope comes from the model's own time effect, `yhat(x, actual sale day) - yhat(x,
window-end day)`, over the fitting sales of the window's last 24 months: a quality-adjusted index
that holds each home's characteristics fixed. The raw monthly median of log price over the same
sales moves with which homes sell as well as with prices, so it is shown only as a check.

<!-- BEGIN GENERATED: trend -->
Log points per year (x 100, about % per year): 12 x the Theil-Sen slope of 24 monthly medians over the fitting portion's last 24 months (results/point_metrics.json, `trend`).

| Test year | Arm | Fitting window ends | Sales in the last 24 months | Quality-adjusted trend | Raw median-price trend |
| --- | --- | ---: | ---: | ---: | ---: |
| 2021 | A | 2020-12-31 | 71,119 | 4.3 | 9.7 |
| 2021 | B | 2020-06-30 | 83,783 | 1.8 | 5.6 |
| 2022 | A | 2021-12-31 | 73,674 | 9.2 | 10.9 |
| 2022 | B | 2021-06-30 | 90,482 | 7.9 | 14.3 |
| 2023 | A | 2022-12-31 | 71,960 | 5.8 | 1.2 |
| 2023 | B | 2022-06-30 | 97,876 | 9.8 | 7.5 |
| 2024 | A | 2023-12-31 | 63,601 | 2.0 | 0.1 |
| 2024 | B | 2023-06-30 | 84,928 | 2.1 | 1.3 |
| 2025 | A | 2024-12-31 | 55,156 | 3.7 | 7.6 |
| 2025 | B | 2024-06-30 | 71,583 | 3.5 | 6.6 |
<!-- END GENERATED: trend -->

The point models, their metrics and the ratio study are in [MODEL_CARD.md](MODEL_CARD.md).

## 14. Demo data (docs/data)

The static demo in `docs/` reads two files written by `scripts/07_export_demo.py` (`make demo`),
and nothing in them is a sale record. `coverage.json` holds aggregates copied from
`results/coverage_grid.json` (validated test sales; coverage with its neighbourhood x month
interval, the shares below and above the interval, median width), with small groups left out and
counted. `profiles.json` holds synthetic typical homes: for each township and each size and age
band, building size and year built are percentiles of the township's recent single-family
validated sales, and every other feature is the median (numbers) or mode (categories) of those
sales, so a profile is a composite. `tests/test_privacy.py` checks the files' keys and minimum
group size, and (slow) that no sale in the 2026 file has every non-calendar feature of a profile.

<!-- BEGIN GENERATED: demo -->
- `coverage.json`: 8 methods x 6 periods (pooled and each test year) x 5 groupings; 2,464 group rows shown and 288 hidden because they have fewer than 300 test sales.
- `profiles.json`: 342 synthetic profiles = 38 townships x 3 size bands x 3 age bands (smaller = 25th percentile, typical = 50th percentile, larger = 75th percentile of building size; older = 25th percentile, typical = 50th percentile, newer = 75th percentile of year built). Pool: validated SF (single-family) sales in the 2025 origin's training window, 2021-01-01 to 2024-12-31, 134,982 sales, at least 441 in every township. Scored with the 2025-origin models as sales on 2025-07-01.
<!-- END GENERATED: demo -->
