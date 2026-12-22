# Design decisions

Design choices made while building the project, and departures from the original plan, with the
date and the reason. Later steps append here; PREREGISTRATION.md section 9 points deviations to
this file.

## 2026-12-09 (step 1: data)

### Data layer

1. **Two interim tables per vintage.** `data/interim/sales_<year>_all.parquet` keeps every row with
   the filter-step flags (used by the contract tests); `data/interim/sales_<year>.parquet` is the
   filtered modeling sample. Downstream code reads the filtered file by default
   (`avmcp.data.load_sales`), so no later step can forget the filters.
2. **What is read.** Features, target, sale date, the two ID columns (hashed at once), the
   validation and filter columns, all `acs5_*` columns with the tract keys and data years, and a
   few audit columns: `meta_year`, `year`, `time_sale_year` (contract), `other_ihs_avg_year_index`
   and the PUMA geoids (R9 area-key check), `char_recent_renovation` (descriptive only, for H4) and
   `meta_township_name` (labels). Never read: names, addresses, `meta_pin10`,
   `meta_tieback_key_pin`, assessed values, tax bills, owner status, deed type.
3. **Hashing.** Salted SHA-256 with a domain tag (`pin` or `doc`), whitespace stripped, first
   8 bytes as a signed int64. With about 400,000 IDs the chance of any collision is below
   1e-8. The same salt serves both vintages so R7 can link homes across files.
4. **Version check.** HEAD before and after the read, so a replacement during the read is caught
   too. `--allow-new-version` records the observed pins in `results/manifest.json` and re-runs the
   contract tests, but does not edit `configs/default.yaml`: re-pinning needs a person to review
   what changed.
5. **Schema check.** The live footer schema must match `configs/upstream_schema_<year>.json`, which
   stores column names and Arrow types only. Footer statistics are not stored, because Parquet
   footers can carry min/max values of string columns, including names.
6. **Class filter as a rule.** Step 1 drops classes with fewer than 1,000 rows in the file (a project
   rule), and the contract test asserts that on the pinned file it drops exactly 218 and
   219. A separate step for a missing proration flag is kept even though it drops no rows.
7. **Unknown validation reasons stop the fetch.** Every reason string must be configured as a price,
   non-market or supplementary reason, so a new upstream reason cannot silently change the flag or
   the H3 groups.
8. **Sales without a validation run** (`sv_run_id` missing; a handful of single-card rows) carry
   no reason and `sv_is_outlier = False`, so they count as validated under both flags, as the CCAO
   treats them. DATA.md reports the count.
9. **Review JSON.** `sv_review_json` holds exactly four keys on the pinned file; it is parsed into
   four columns and the raw string is dropped. The parser rejects any other key.
10. **Step-1 scope on the test years.** Only data-contract facts were computed for 2021-2025 (row
    counts, flag counts, the contract's yearly medians, the review and ACS-vintage facts of the data
    contract). Extra descriptive checks (H3 flag-type counts, the IHS area key,
    tract vintages) use 2017-2020 rows only. The test-year share of tracts missing from 2019 is left
    to the step that builds the income groups.
11. **DATA.md is partly generated.** Count tables sit between markers and are written by
    `scripts/make_data_md.py` from `results/`, which `make data` runs; the prose has no counts. This
    keeps every number traceable to a results file.
12. **pandas 3.** Flags with missing values are read as nullable booleans (`boolean`), so missing
    multi-card and proration flags are counted, not coerced.

### Sources and standards

13. **IAAO edition.** The IAAO approved a new *Standard on Ratio Studies* in September 2026
    (docs/prior_work.md). The project cites the 2026 edition. Its COD, PRD and PRB ranges match
    the 2013 edition's; it adds the Vertical Equity Indicator (VEI) as the preferred
    vertical-equity measure, so the VEI is added as a secondary, descriptive point metric.
14. **AVM rule.** The interagency AVM quality-control rule (89 FR 64538) covers mortgage
    originators and secondary market issuers, not tax assessors, so the README may cite it only as
    context for lenders' AVMs.
15. **No comparable CCAO performance figures** were found; step 2 states this next to its COD, PRD,
    PRB and VEI.

### Protocol details fixed before any model (in PREREGISTRATION.md, commit e186ad0)

16. **Basic model (R3).** The pilot's exact 25 features were not recorded, so a 25-feature set
    (2 coordinates, sale day, class, township, 20 characteristics) is pinned in
    `configs/features.yaml`, and R3 uses the same LightGBM settings as the full model so that only
    the features differ.
17. **Early stopping, then refit.** Early stopping picks the number of rounds; the model is refit
    on the whole fitting portion with that number, so arm B's most recent three months are not
    lost to validation.
18. **Tuning criterion.** RMSE of log price on validated July-December 2019 sales, with forward
    predictions (time frozen at 30 June 2019 plus the trend correction).
19. **gamma and rho selection.** The H2 rule applied to validated 2020 sales: the narrowest value
    whose worst-decile coverage is at least 88%, else the highest worst-decile coverage.
20. **ACI details.** alpha stays 0.10 for January and February; from March it uses the miss rate
    of month m-2 (one-month reporting lag); updates come from validated test sales of the decile;
    the same alpha path is applied when scoring all sales (H3).
21. **TCP weights.** rho to the number of whole months from the sale's month to December of t-1;
    the test point has weight 1 (Barber et al. 2023).
22. **CQR.** Quantile models at 0.05 and 0.95 with the frozen settings; crossing quantiles are
    re-sorted before conformalization.
23. **sigma-hat for NCP.** A LightGBM L2 regression of out-of-fold absolute residuals, floored at
    its 1st percentile on the fitting portion; fixed in advance rather than tuned.
24. **R8** is an evaluation split by class group with the same models (no refit). **R4** covers the
    methods that need no new models; CQR-B at 80% and 95% only if time allows.
25. **Decision-rule constants** (`configs/default.yaml`, `decision_rules`): H1 "material gap" means
    pooled bottom-decile SCP-A coverage below 88% with a gap CI excluding zero; the H4
    memorization check calls the groups alike if the CI of their difference lies within +/-5
    points; the coarser-block CI is reported where it is more than 25% wider; R11 flags coverage
    changes above 1 point.

### Environment and repo

26. **OpenMP.** LightGBM 4.7's macOS wheel needs `libomp`; it was installed with Homebrew.
27. **PLAN.md is tracked** as the build log (one line per finished step), so the history of the
    build is visible with the code.
28. **LICENSE holder** (replaced by decision 100).

## 2026-12-09 (corrections to step 1)

A re-check of the step-1 work found the issues below; each entry gives the change and its reason.

### Reproducibility on a fresh clone

29. **Salt-free split keys.** The salted `pin_id` and `doc_id` change with every
    new `.salt`, so a split drawn from their values or their sort order would differ on a fresh
    clone, and step 6's fresh-clone `make all` would not reproduce `results/`. The fetch now also
    stores `pin_bucket` and `doc_bucket`: the first 14 bits of SHA-256 over a fixed public key
    (`configs/default.yaml`, `splits.key`), the ID type and the raw ID, computed before the raw IDs
    are dropped. `avmcp.splits.in_split(buckets, share, seed, purpose, bits)` maps
    SHA-256(seed, purpose, bucket) to a uniform number. A uniform key per PIN was considered; a
    14-bit bucket is used instead because a full-precision key from a public key is a
    reversible, unique identifier (PINs are public and few), while a bucket holds several homes
    (4 to 40 PINs, median 19, in the 2026 file: `results/data_2026.json`, `raw.split_buckets`)
    and is still fine-grained enough for 10% and 20% splits. Rules for every later step:
    - never derive randomness from `pin_id` or `doc_id` values or their order;
    - PIN-grouped splits (arm A, its early-stopping subset, the H1 in-window halves, R6) use
      `pin_bucket`; R5's row-level split uses `doc_bucket`;
    - each split is named by its purpose string, which must include the origin if a split should
      differ between origins (step 2 decides and records which).
30. **The tracked manifest is salt-free.** `results/manifest.json` keeps the pins,
    counts and, per interim file, a content fingerprint (`avmcp.data.content_fingerprint`): SHA-256
    over every column except the salted IDs (pandas `hash_pandas_object`, with names and dtypes)
    plus the IDs' grouping as first-appearance codes, which are the same under any salt. The
    fetch time, read seconds and the size and SHA-256 of the salted files go to the untracked
    `data/interim/fetch_<year>.json`. The fingerprint depends on the pandas version, which
    `uv.lock` pins and the manifest records. A slow test recomputes it from the interim files.
    Checked on 2026-12-09: a fresh clone with its own new salt ran `make data`, left every
    tracked file unchanged (manifest, both data JSONs and DATA.md byte-identical) and gave the
    same buckets and the same PIN-grouped split, while its salted IDs and file hashes differed.

### Data description

31. **The 2025 review is the CCAO's asymmetric rule, not "analyst decisions override the
    algorithm".** The final review label (`sv_outlier_reason`, `Review: ...`) and
    the final `sv_is_outlier` follow a rule that `avmcp.data.final_label_rule` reproduces on every
    reviewed row: a major characteristic or class change makes any sale an outlier; for an
    algorithm-flagged sale the answers decide (flip, then not arm's-length, else cleared); an
    algorithm-kept sale stays valid even when the analyst answered not arm's-length or flip. The
    model-res-avm README's sale-validation section agrees: the only sales it excludes because of
    analyst review are homes whose square footage or age is badly wrong. `review_label()` is
    renamed `final_review_label()` so it cannot be mistaken for the analyst's answers;
    `analyst_review_groups()` gives the answer-based groups. DATA.md section 6 now calls the labels
    final review labels, states the rule, says "all" where it said "almost all", and has a
    generated cross-tab of the answers by algorithmic flag. The slow contract test pins the counts.
    A precision note on the review: the algorithm kept 1,132 reviewed sales the analyst answered
    not arm's-length; 1,017 of them keep the final label `Valid Sale` and
    the other 115 are outliers for a characteristic or class change. The test pins both.
32. **Clarification, dated 2026-12-09 and made before any model:** the 2025 human-review
    cross-check groups sales by the analyst's answers (`is_arms_length`, `is_flip`,
    `has_characteristic_change`, `has_class_change`), not by the final label. It is item 5 of
    PREREGISTRATION.md, Amendment 1, and RESULTS.md lists it.
33. **Multi-card prices.** Every multi-card document repeats one sale price on all
    its card rows (none has two prices, none spans two PINs), so DATA.md no longer says the price
    is split or prorated across cards. Proration is described separately: a building spanning
    several parcels, valued as a share per parcel (`meta_tieback_proration_rate`; model-res-avm
    README). The pooled facts are in `results/data_<year>.json` and asserted in the contract test.
34. **Footer statistics.** The column data of names, addresses, `meta_pin10` and
    `meta_tieback_key_pin` is never requested, but the Parquet footer every reader fetches carries
    min/max statistics for those columns (re-checked by reading the footer and printing booleans
    only). DATA.md and the README now say that the footer passes through memory and its statistics
    are never accessed or written, instead of "never downloaded, decoded or written". Item 2 above
    ("never read") refers to column data in the same sense.

### Tests

35. **Privacy tests.** The PIN pattern also catches PINs written as floats (`.0`
    and e-notation), and JSON numbers are checked by value. The scan covers every git-tracked text
    file except `uv.lock`, plus every file under `results/`, `figures/` and `docs/`, tracked or
    not. `pin_id`, `doc_id`, `pin_bucket` and `doc_bucket` are forbidden JSON keys. CSV and TSV are
    banned outside `data/` outright (all results are JSON), so a row cap for CSV files is not
    needed; JSON lists in `results/` and `docs/` are capped at 1,000 entries. The largest planned
    aggregate list is the 848 neighbourhoods, and bootstrap replicate draws are not stored, only
    their CIs. A later step that needs a longer aggregate list must raise the cap and say why here.
    A legitimate 10- or 14-digit whole number in an output (for example a sum of sale prices) must
    be stored in other units, such as millions. Test fixtures build synthetic PINs at run time so
    the repo holds no PIN-shaped literal. DATA.md section 2 lists what the tests check and what they
    cannot.
36. **Tests that checked less than their names:**
    - `tests/test_fetch.py` runs `scripts/01_fetch.py`'s `main()` with the network stubbed: a pin
      mismatch stops before any read, and a change between the HEADs before and after the read
      aborts with nothing written. urllib raises `HTTPError` on a 403 before the status branch is
      reached, so `fetch.head` now turns it into a `VersionMismatch`; both paths are tested.
    - **Checks for the point-model step:** call `avmcp.features.check_model_features` on every model's feature
      names at fit time, and save every model as LightGBM text under `data/models/` (nothing else
      there: every `.txt` file there must be a LightGBM model, and pickled or binary model files
      fail the test). `test_saved_models_use_only_whitelisted_columns` fails instead of skipping
      once `results/point_metrics.json` exists without such models. Paths containing `r11` may add
      `acs5_*` inputs and paths containing `r9` a derived, non-upstream input.
    - The contract test rebuilds the filter cascade from `meta_class`, `ind_pin_is_multicard` and
      `ind_pin_is_prorated` and compares it with the stored `flt_*` columns.

### Pre-registration and the feature table

37. **Amendment 1** is appended to PREREGISTRATION.md under "Amendments" in its
    own commit, with the registered text untouched, instead of living only in this file: the
    project's rule for changing the pre-registration asks for a dated Amendments section in a new
    commit. This entry and a listing in RESULTS.md point to it. It defines the best tier-aware method (the H2 winner, else
    MCP-dec), has H4 report coverage and both miss shares for both groups, lists in full the
    test-year facts known at registration, writes out the interval score, fixes the cross-check
    groups (item 32) and records the split keys (item 29). It was checked first that no model,
    interval or evaluation code or result existed.
38. **RESULTS.md exists from now on** as a stub with the registration commit, the amendments and a
    deviations list, and no numbers. `scripts/make_report.py` writes only between
    generated markers and keeps those sections.
39. **The 95th-percentile thresholds** stay excluded, now with redundancy as the
    reason: the kept `ind_land_gte_95_percentile` and `ind_bldg_gte_95_percentile` flags encode a
    home's position against them. The flags share the thresholds' unknown computation window; the
    README's limitations list this mild look-ahead next to the other yearly joined features.

## 2026-12-09 (step 2: point models)

### Splits, features and fitting

40. **Each origin draws its own random split.** Decision 29 left open whether a split's purpose
    string includes the origin. Arm A's calibration split, its early-stopping subset and
    sigma-hat's folds use `arm_a_calibration/<t>`, `arm_a_early_stopping/<t>` and
    `sigma_folds/<t>`, so the five test years are five independent random holdouts rather than one
    draw carried through all of them. R6 (calibration seeds) still varies the seed on top.
41. **Feature matrix.** The 34 whitelisted columns typed string or dictionary upstream are LightGBM
    categoricals; all origins share one dictionary of levels, the sorted distinct values in the
    filtered file. The dictionary holds codes (neighbourhoods, classes, districts), never a price,
    and a level first seen after a model's window is simply unseen by that model. A value outside
    the dictionary (possible only in another file vintage) becomes missing. Booleans become 0/1
    with missing kept missing; every other input is float64.
42. **Early stopping.** Arm B's early-stopping months (April-June of t-1) come after the rows its
    early-stopping fit trains on, so their `time_sale_day` is frozen at 31 March of t-1, the same
    rule as every forward prediction; no trend correction is added during early stopping, which
    only counts rounds. Arm A's early-stopping homes lie inside the window and keep their dates.
    Quantile models stop on the quantile loss, the others on squared error.
43. **Determinism and caching.** LightGBM runs with `deterministic=true`, `force_col_wise=true`, the
    config seed and 5 threads, so a rerun on the same machine reproduces every model. Each saved model
    carries a key over its parameters, inputs and rows (a digest of the row masks, and of the target
    for sigma-hat); a run loads a saved model only when the key matches, so an interrupted run
    resumes without mixing settings.

### Tuning (2020 origin)

44. **Grid order and timing.** The 16 configurations with learning rate 0.05 run first, so the
    pre-registered fallback (fix the rate at 0.05 if the grid runs past two hours) would never
    discard finished fits. It was not needed: all 32 configurations ran in about seven minutes
    (`results/runtime.json`). Each configuration was early-stopped, refit, given its own trend
    correction and scored on validated July-December 2019 sales, as the selection rule asks. The
    selected settings are in `configs/frozen.yaml` and every configuration's score is in
    `results/tuning.json`; the grid's scores lie close together, so the choice matters little.
45. **ACI gamma and TCP rho are chosen in step 3, still on the 2020 origin.** They need the conformal
    methods (Mondrian quantiles by decile, the ACI update, the time-decay weighted quantile) that
    step 3 implements and tests. `make tune` already fitted the 2020 origin's arm A and arm B models
    and cached their predictions (`data/predictions/origin_2020.parquet`), and
    `configs/frozen.yaml` holds an empty `conformal` block. Step 3 chooses gamma and rho on
    validated 2020 sales with the registered rule, writes them there and adds that step to
    `make tune` before computing any 2021-2025 interval. No 2021-2025 interval or coverage exists.
46. **The 2020 origin fits only what tuning needs** (arm A and arm B). Nothing about 2020 is
    reported; `results/tuning.json` holds only the grid's July-December 2019 validation scores.

### Companion models

47. **Quantile models (CQR)** get the same forward treatment as every prediction: time frozen at
    30 June of t-1 plus arm B's point-model trend correction (the market level), not a trend of
    their own. The uncorrected values are saved too, so R2 can drop the correction for CQR as well.
    Crossing quantiles are left as fitted; the interval code re-sorts them (decision 22).
48. **sigma-hat.** The three fold models reuse arm B's number of rounds instead of early stopping
    of their own (to save compute) and predict their held-out fold at each sale's own date (the
    rows are inside the window). The sigma-hat model regresses the absolute out-of-fold residuals
    with squared error, stopping early on the last three fitting months like arm B. Its forward
    predictions freeze time with no trend correction (it is a scale, not a price level), floored at
    the 1st percentile of its in-sample predictions on the fitting portion. The fold models are
    saved as text models too, so the whitelist test sees every model.
49. **Basic model (R3)** is fitted on both arms, each with its own trend correction, so R3 can
    compare any method between the basic and the full model.

### Metrics and the ratio study

50. **Ratio-study implementation.** `avmcp.ratio_study` follows the 2026 IAAO standard and
    reproduces its worked example exactly (Table 10.2: median ratio, COD, PRD, PRB with its 90%
    interval, VEI with its 90% interval), checked during development. The example's data are not
    copied into the repo because the standard is a copyrighted document; `tests/test_ratio_study.py`
    uses hand-computed cases instead. The VEI ranks sales with type-7 positions (the standard
    allows type 6 or 7; type 7 is numpy's default) and uses the standard's 90% intervals.
    Pass/fail: COD at most 15 and PRD and PRB inside their ranges, all on the point estimate; the
    VEI by the standard's outcome table (inside the range, or outside with an interval that
    overlaps it).
51. **No outlier trimming for the ratio study.** IAAO ratio studies usually trim ratio outliers. The
    validated sample is already screened by the CCAO's price-based sale validation, and trimming
    the model's worst forecasts would flatter a year-ahead forecast, so the statistics use every
    validated test sale (and, as a check, every test sale).
52. **What `results/point_metrics.json` holds:** RMSE, MAE and R-squared of log price, MdAPE in
    dollars, the median and mean log residual, and the ratio study, for arms A and B and the basic
    model on both arms, each with the trend correction on and off (R2), on validated and on all
    test sales; by test year, pooled over 2021-2025, and by the reference predicted-price decile
    (arm B's trend-corrected prediction, cut points from arm B's calibration predictions, the
    grouping every interval method will use). Fitted rounds, row counts and trend slopes are
    included; wall-clock times are not (decision 53).
53. **`results/runtime.json` is volatile.** It holds wall-clock times, which change on every run, so
    it is the one tracked results file a fresh-clone rerun is not expected to reproduce byte for
    byte (decision 30).
54. **Where the trend check lives.** The raw-median slope belongs next to the
    quality-adjusted one in DATA.md, which until now held no model output. DATA.md gets a section
    13 with that one generated table and its intro says so; MODEL_CARD.md repeats it with the
    point metrics. `make point` regenerates both files.
55. **PRB is not shown by price tier in MODEL_CARD.md.** PRB by tier was planned. Inside a
    predicted-price decile the predictions are nearly equal, so the value proxy varies mostly with
    the sale price and the within-decile PRB is pulled strongly negative by sale-price noise;
    `results/point_metrics.json` keeps it for every decile, but the card shows the median ratio,
    COD, MdAPE and median residual by tier instead, with generated sentences that contrast the
    predicted-price grouping with the VEI's value-proxy grouping. The overall PRD, PRB and VEI by
    year remain the vertical-equity statistics.
56. **The post-COVID indicator and the trend index (kept as registered, flagged).** The registered
    time effect moves only `time_sale_day` and keeps the other calendar inputs, including
    `time_sale_post_covid`, at their actual values. For windows that span March 2020 (the 2021 and
    2022 origins) a price shift the model assigns to that indicator is then left out of the slope.
    This was noticed in step 2 after looking at the 2021 forecasts (the full model's slope sat below
    the basic model's, which has no such indicator). Because it was noticed after test-year output
    existed, the registered definition stays primary; MODEL_CARD.md and DATA.md show the full and
    basic models' slopes side by side, and R2 (trend correction off) brackets the effect on
    coverage. A variant that moves `time_sale_day` and `time_sale_post_covid` together would be a
    post-hoc sensitivity check, to be labelled as such if a later step runs it.

## 2026-12-09 (step 3: intervals)

57. **ACI gamma and TCP rho, chosen on the 2020 origin before any 2021-2025 interval** (decision
    45). `scripts/03_intervals.py --tune` (now the second step of `make tune`) reads only
    `data/predictions/origin_2020.parquet` and applies the registered rule to validated 2020 sales.
    ACI-dec: gamma 0.05 is the narrowest value whose worst 2020 decile reaches 88%. TCP: no rho
    reaches 88% (its worst 2020 decile stays near 56-57%, like SCP-A's), so the rule's fallback
    takes the highest worst-decile coverage, rho 0.98. Scores: `results/tuning_conformal.json`;
    values: `configs/frozen.yaml`. Committed in dc0919f before the default run first executed.
58. **Conventions in `avmcp.conformal`.** Intervals are closed (covered when l <= y <= u). Ranks and
    weighted shares carry a 1e-9 tolerance so floating error in (n+1)(1-alpha) never moves a rank.
    The weighted quantile puts the test point's weight at +inf (+inf when the calibration weight
    cannot reach the level), so unit weights reproduce split conformal exactly (tested). A Mondrian
    group without calibration scores gets +inf; none occurred (each decile has about 10% of arm
    B's calibration set by construction; `results/intervals.json`, `n_cal_b_by_decile`).
59. **Mondrian groups and ACI.** MCP-dec, MCQR-dec and ACI-dec group arm B's calibration rows by
    the same reference deciles as the test rows. ACI-dec runs one monthly path per decile on
    MCP-dec's calibration scores, learns only from that decile's validated test sales, and gives
    flagged sales the same monthly quantile (decision 20). Every path (alpha and q by month) is in
    `results/intervals.json`.
60. **Relative width** uses the method's own arm's trend-corrected prediction as the centre: arm
    A's for SCP-A and TCP, arm B's for every other method, including CQR-B and MCQR-dec, whose
    bounds are not centred on it. A constant-width method has one relative width per year, so its
    pooled median depends on the mix of years in the group: SCP-B's bottom-decile width ratio to
    SCP-A (0.952) differs from its overall ratio (0.994) for that reason alone.
61. **What step 3 wrote, and what it left for step 4.** `data/intervals/origin_<t>.parquet`
    (git-ignored) holds every test sale, validated and flagged, with both centres and each method's
    bounds. `results/intervals.json` records calibration sizes, quantiles and ACI paths.
    `results/coverage_first.json` is the first coverage table: validated test sales only, point
    estimates only. Coverage of all sales (H3), the H1 decomposition, H2's rule, H4 and every
    robustness variant are left to step 4. `build(columns=...)` swaps the prediction columns for R2 and R3
    while keeping the reference deciles fixed.
62. **Methods built:** the six must-have methods and both next-tier methods (NCP-B, MCQR-dec) for
    all five test years. MCP-twp (optional) and WCP-oracle and CC (stretch) are not built; step 6
    may add them. Only methods built for all five years are H2 candidates.
63. **A bug check against the planning-stage spot check (not a finding).** Before the bootstrap,
    the first coverage table (`results/coverage_first.json`, `methods.<id>.summary`) was compared
    cell by cell with a rough spot check made while the project was planned (an untuned
    HistGradientBoosting model). Its numbers are not results of this project and are not cited
    here (PREREGISTRATION.md, "What was known when this was written"), and no cell differed enough
    to suggest a bug. The largest differences were CQR-B's coverage and width in the cheapest
    decile, which move together (more coverage, wider intervals). Checked: the conformal correction
    is small (q 0.037-0.060 log points by year) and no quantile prediction crosses
    (`results/intervals.json`), and in the cheapest decile the quantile models' own median spread
    (q95 - q05, before the correction) is 1.545 log points against CQR-B's median log width of 1.646
    (pooled 2021-2025, validated sales; `results/coverage_first.json`, `methods.cqr_b.summary`). So
    the width comes from the tuned LightGBM quantile models themselves. That they spread more in the
    cheapest tier than the spot check's model did is the most likely reason for the difference, but
    it is an inference: the spot check did not record its own spread (decision 72).

## 2026-12-09 (corrections to steps 2 and 3)

A re-check of the work of steps 2 and 3 found the issues below; each entry gives the change and
its reason.

64. **The fast suite failed on a fresh clone.**
    `test_saved_models_use_only_whitelisted_columns` decided that the point models had run from the
    tracked `results/point_metrics.json`, so a fresh clone (no `data/`) failed it, and so would CI.
    It now decides from `data/predictions/origin_*.parquet`, which is git-ignored and written by the
    same run as the models: it skips without them and still fails when predictions exist without
    saved models. This replaces decision 36's trigger (`results/point_metrics.json` existing).
    `make fresh-check` runs CI's steps (locked environment with the cross-check extra, ruff, fast
    tests) on a clone of HEAD in a temporary directory; on HEAD after these fixes it is clean: ruff
    passes and 123 fast tests pass, with 3 skipped for want of `data/` (the saved-model check, the
    interim-file privacy check and the step-5 demo check). Step 6 runs it before the fresh-clone
    `make all`. The step-3 line of PLAN.md ("111 fast + 23 slow tests pass") held only on a machine
    with `data/`.
65. **Tests of `build()` in `scripts/03_intervals.py`.** `tests/test_intervals.py`
    builds a synthetic origin (arm-A-only, shared and arm-B-only calibration homes, 2021 test sales
    with about 12% flagged) and checks: every method's bounds against an independent re-computation
    (the ceil((n+1)(1-alpha))-th score written out, TCP's weights from the sale month to December of
    t-1, rho = 1 giving SCP-A); decile cut points from arm B's calibration predictions, unchanged
    when calibration prices are shuffled or arm-A-only predictions move; every non-ACI bound
    unchanged when all test prices change; ACI unchanged when flagged test prices change, and
    changed by April's validated prices only from June on; one ACI quantile per decile and month for
    validated and flagged sales; arm-A methods blind to arm-B-only calibration rows and the reverse;
    CQR's uncorrected quantile spread (decision 72); and the R2 and R3 column swaps keeping the
    deciles. Each of twelve deliberate wiring errors, run on a copy of the script, makes at least
    one test fail or error: ACI learning from flagged sales, with no reporting lag, or with flagged
    sales kept on the first month's quantile; decile cut points from prices or from both calibration
    sets, or a variant moving the decile reference; SCP-A calibrated on both calibration sets; TCP's
    weights reversed, anchored at the window start or six months late; TCP centred on arm B; MCP-dec
    at alpha/2. `variant_columns()` builds the column sets of the robustness variants and refuses to
    swap the decile reference; `R2_COLUMNS` and `R3_COLUMNS` are the ones step 4 uses (R3 changes
    only the point predictions: the quantile and sigma-hat models exist for the full feature set
    only).
66. **The full model is barely more accurate than the basic model.** Step 2 reported
    both but did not say so. Pooled over 2021-2025 on validated sales, the full model's next-year
    RMSE of log price is 0.3003 against 0.3036 for arm A (1.1% lower) and 0.3106 against 0.3129 for
    arm B (0.7% lower); the basic model is lower in 2021 on arm A and in 2021 and 2024 on arm B
    (`results/point_metrics.json`, `pooled_2021_2025`, `by_year`). On arm A's calibration homes,
    inside the fitting window, the full model's RMSE is 0.6% to 1.3% lower across the five origins,
    and on arm B's calibration half-year between 0.1% higher and 2.3% lower (`calibration_rows`). In
    the ten full models, categorical inputs carry 71% to 76% of the split gain;
    `loc_school_secondary_district_geoid` leads in all ten, with 38% to 42% alone
    (`gain_importance`). MODEL_CARD.md now has a generated block (`full_vs_basic`) with these
    comparisons, and a limitation saying the extra features add little accuracy; the block is built
    from two new parts of `results/point_metrics.json`: `calibration_rows` (each point model's
    accuracy on its own arm's calibration sales: arm A's held-out homes inside the window, arm B's
    six months after its window) and `gain_importance` (each model's split-gain share of its
    categorical inputs and its top five inputs). Further diagnostics on the 2020 origin (the
    basic model, stronger categorical regularisation, categoricals as integer codes) were not
    repeated, and nothing is retuned: the frozen settings stay. R3 keeps its registered comparison
    and rule but is read as the sensitivity of the gap to the feature set, not to model strength
    (PREREGISTRATION.md, Amendment 2, committed alone before any R3 interval or coverage existed,
    with two same-day corrections, each committed alone: the R2/R3 column sets already existed,
    contrary to its "no robustness code existed", and it had shortened a quotation). Fallback wording that presents the full model as the stronger one ("a basic model left an
    A-point gap, and the full model leaves B points") is not used. A variant with stronger categorical regularisation, if a later step runs
    one, is a labelled post-hoc check chosen on the 2020 origin only.
67. **The tracked gamma and rho record is tested:** `results/tuning_conformal.json`
    must use the 2020 origin, exactly the registered gamma and rho grids, the registered threshold
    and minimum group size, selections that `choose()` reproduces, and the values in the conformal
    block of `configs/frozen.yaml`. It runs on tracked files, so CI runs it too.
68. **MAPIE and crepes cross-check.** `tests/test_crosscheck.py` compares the
    in-house split conformal with MAPIE 1.6 (`SplitConformalRegressor`) and crepes 0.9
    (`ConformalRegressor`), CQR with MAPIE (`ConformalizedQuantileRegressor`, symmetric correction,
    which is Romano et al.'s CQR), and normalized and Mondrian split conformal with crepes, on
    simulated data: all bounds agree to 1e-12. One convention differs: when (n+1)(1-alpha) is a
    whole number, crepes takes one rank higher than the textbook rank, through floating-point error
    in 1 - 0.9; MAPIE and the in-house code agree there. A test shows the case, and the other tests
    use calibration sizes that avoid it. The tests skip without the `crosscheck` extra;
    `make setup`, `make fresh-check` and CI install it, so they run everywhere the suite runs. The
    pyproject comment now points to a file that exists.
69. **Stale status text.** RESULTS.md no longer says no model has been fitted, and
    the README's command list has `make intervals`, says that `make tune` also freezes gamma and
    rho, and lists `make fresh-check`. Neither file holds a number.
70. **The trend index's rows are tested on the saved models.** `trend_index`
    refuses only rows after the window end, and arm A's calibration homes lie inside the window, so
    only the caller (`fit_point_like` passes the fitting mask) kept them out. A slow test in
    `tests/test_trend.py` now recomputes, for every saved model
    with a trend (the 2020 origin's two models and the full and basic models of both arms for
    2021-2025), the fitting rows of the window's last 24 months from `arm_a_masks` or `arm_b_masks`
    and requires the sidecar's `trend.rows` to equal it, and, for arm A, to be smaller than the
    count over all window rows of those months. An alternative (passing the calibration
    mask into `trend_index` and asserting that it is disjoint from the trend rows) would still rely
    on the caller passing the right mask; the test checks the saved models against masks recomputed
    independently.
71. **What `--tune` reads.** The docstring of `scripts/02_point_models.py` said no
    2021-2025 row is read by `--tune`. Every run loads the whole filtered file, and the category
    dictionary spans all years (decision 41: codes, never prices). It now says that, and that no
    2020-2025 sale enters a fit, early stopping, a trend index or the grid's score; the 2020 sales
    only get predictions, which `03_intervals.py --tune` scores. Building the dictionary from window
    rows only was not adopted: it would change the category codes of every model, and a check found
    the 2020 score unchanged with a pre-2020 dictionary.
72. **Evidence for CQR-B's width in the cheapest decile.** Decision 63 said the
    width comes from the quantile models spreading more in the cheapest tier than the spot check's
    model did, but nothing in `results/` showed the spread. `results/intervals.json` now holds, for
    CQR-B and MCQR-dec, the median spread of the quantile models (q95 - q05 in log points, before
    the conformal correction) over validated test sales by decile and year
    (`median_quantile_spread_by_decile`), and `results/coverage_first.json` the pooled spread by
    decile (`pooled_median_quantile_spread_by_decile`) with, in each summary, the cheapest decile's
    spread next to its median log width (`bottom_decile_median_quantile_spread`,
    `bottom_decile_median_log_width`). Pooled over 2021-2025 on validated sales, the cheapest
    decile's median spread is 1.545 log points against CQR-B's median log width of 1.646
    (`methods.cqr_b.summary`), so the conformal correction adds little. Decision 63 now says this,
    and calls the comparison with the spot check's model "most likely": the spot check did not
    record its own quantile spread.
73. **ACI-dec learns from a validation flag set with hindsight.** ACI-dec updates
    each decile's alpha from the misses of validated sales two months earlier (decisions 20 and 59).
    "Validated" is the CCAO's algorithmic flag, set by validation runs that compare each sale's
    price with its peer group (DATA.md, section 5) and that ran after the sales: the `sv_run_id` of
    almost every row starts with 2026-07-23, and a few 2017-2023 rows carry 2024-01-19. So ACI-dec
    assumes that the flag known two months after a sale would have been the published one; a
    real-time flag could differ, for example if the peer-group statistics include later sales. Two
    things limit the effect: flagged test sales get the same monthly quantile as validated ones (so
    the flag decides only what ACI learns from), and H3 scores all sales under the same alpha path,
    which shows how the method covers the sales it did not learn from. A variant that learns from
    all test sales needs no flag; if step 4 runs it, it is a labelled post-hoc sensitivity check. The
    README's limitations state the assumption.
74. **Model cache keys include the content of the inputs.** A fit key (decision
    43) held the parameters, column names, row masks and the literal "log_price" (and sigma-hat's
    target), but nothing else about the data, so a changed interim file or feature-matrix
    construction with identical masks would have reloaded a stale model. `point.inputs_digest` now
    hashes what every fit reads (the feature matrix as built, with `avmcp.data.content_fingerprint`;
    the category dictionary, whose order sets LightGBM's category codes; the target; the sale dates)
    together with `FEATURE_FRAME_VERSION`; `fit_key` requires this digest and also hashes the
    version. The digest is salt-free (no salted ID is an input), like the manifest fingerprint
    (decision 30). Bump the version whenever `feature_frame`, `category_levels` or the target change
    meaning. This is used instead of the manifest's fingerprint of the interim file, which covers
    columns no model reads and is only as current as the last `make data`. The new keys invalidated
    every cached model, so `make tune` and the 2021-2025 fits were rerun: the 32 grid configurations
    reproduced their scores and rounds, the same settings, gamma and rho were selected, all 52
    LightGBM text models came out byte-identical (SHA-256) and all six prediction files identical
    value for value, so the refit itself changed no tracked result. Wall-clock times differ between
    runs: `results/runtime.json` now holds the refit's, so the seven minutes of decision 44
    and the 24 minutes of PLAN.md's step-2 line describe the first run.

## 2026-12-09 (step 4: evaluation and robustness)

75. **One set of block draws per purpose, shared by every method.** `avmcp.bootstrap.BlockBootstrap`
    draws, once, how often each block is picked in each replicate, within each stratum (test year),
    from `SeedSequence([seed, sha256(purpose), stratum])`; every statistic is a ratio of block sums
    multiplied by these counts, so all methods (and a robustness variant and the primary run) are
    paired, and a rerun on any machine gives the same replicates (rerunning `make evaluate` wrote
    byte-identical results). Purposes: `test/nbhd_month` (primary, 2,000), `test/nbhd_year` (the
    coarse check, 2,000), `in_window/nbhd_month` and `in_window/nbhd_year` (H1's in-window rows,
    drawn independently of the test draws, as registered), `test/nbhd_month/medians` (500, for
    median CIs) and `robustness/nbhd_month` (500). Pooled statistics add the strata. The bootstrap
    holds models and calibration quantiles fixed, as registered.
76. **The coarse-block rule is applied to every H1-H4 readout in `results/headline.json`:** H1's
    levels and gap, the pooled decomposition, H2's worst decile-years and fallback differences, H3's
    levels, changes, flag-type parts, 2025 final-flag numbers and flagged shares, H4's group cells,
    contrasts and the memorization check. Each such number carries `ci_nbhd_month`,
    `ci_nbhd_year`, their width ratio and the reported `ci` (the coarse one where it is more than
    25% wider). Yearly values and the secondary and robustness readouts use the primary blocks only
    (they are descriptive; PREREGISTRATION.md section 6 names H1-H4). Most headline intervals widen
    by more than 25% under neighbourhood x year blocks, so RESULTS.md mostly shows the coarse ones.
77. **Worst-group intervals include the choice of the worst group.** The point estimate is the
    minimum of the cells' point estimates; the interval is the percentile interval of the
    per-replicate minimum over the same eligible cells (for H2: 10 deciles x 5 years, each with at
    least 300 validated sales, so the 300 filter never binds). H2's rule uses point estimates, as
    registered; the intervals are context.
78. **Medians.** Point medians use all sales (`np.median`); their intervals come from 500
    replicates with row weights from whole blocks and the lower weighted median. Methods with one
    width per test year (SCP-A, SCP-B, TCP) or per decile-year (MCP-dec) have medians that take few
    distinct values, so their intervals can collapse to a point; RESULTS.md says so instead of
    smoothing.
79. **Small cells.** `results/coverage_grid.json` gives only the count for cells with fewer than 30
    sales (aggregates only; no coverage from a handful of sales). Worst-group readouts keep the
    registered 300-sale minimum (`groups.min_test_sales_for_worst_group`).
80. **Groups.** Reference deciles are those of `data/intervals` (arm B's trend-corrected prediction,
    cut points from arm B's calibration predictions). Townships are `meta_township_code`. Income
    quintiles use tract median household income from the ACS 2019 vintage: a tract's value is the
    median over its rows whose ACS data year is 2019, else over the nearest data year (ties to the
    earlier year); cut points are weighted by each origin's validated training-window sales per
    tract; tracts without a value form a "missing" group (one validated test sale). 96.3-96.6% of
    test sales have a 2019-vintage value (`results/secondary.json`). Class groups: 211 and 212 vs the rest.
    Repeat sale (H4): the home has a validated sale in the origin's training window; "any earlier
    filtered sale": the home has a filtered sale on an earlier date anywhere in the sample.
81. **H1 decomposition.** Arm A's calibration homes of each origin are split into halves with the
    salt-free key (`h1_in_window_halves/<t>`, 50%); the SCP quantile of one half is scored on the
    other and both directions are averaged. Decile cut points come from arm A's calibration
    predictions of the same origin, for both the in-window and the next-year evaluation. Windows of
    consecutive origins overlap, so pooled in-window coverage adds five windows (stratified by
    origin), with blocks of neighbourhood x calendar month.
82. **Memorization check groups.** A repeat sale belongs to the "fitting portion" if its home's
    salt-free bucket is outside arm A's calibration split for that origin (so its window sale was
    in the fitting rows) and to the "calibration portion" otherwise; the same split function as the
    models (decision 31), so the grouping matches the fits exactly.
83. **H2 leave-one-year-out.** The four-year width is the median relative width pooled over the
    four kept years; the worst decile-year is the minimum over their 40 cells. No method qualified on
    any four-year set, so each choice is the registered fallback (highest worst decile-year, ties to
    the narrower). The held-out worst deciles are reported with the interval of the minimum over
    that year's ten deciles.
84. **H3 extras.** The flagged share by sale-price decile uses cut points from each test year's own
    sale prices (all sales); it is a descriptive contrast. Shares by flag type get intervals like
    every other H3 number.
85. **Months since the previous sale (H4).** From the home's latest validated training-window sale
    to the test sale (days / 30.44), for repeat sales above vs inside SCP-A's interval; medians with
    the 500-replicate intervals of decision 78.
86. **How robustness checks are read.** Every variant is scored on the same test sales with the
    same 500-replicate draws as a primary copy, so each change is paired; R1 uses the primary 2,000
    draws and equals H3. A check re-reads only the conclusions whose inputs it changes: H1 (SCP-A,
    the registered rule), H2 ("holds" = again no method qualifies among the variant's methods), H3
    (the bottom-decile change's interval lies below zero) and H4 (the contrast's interval lies above
    zero). R4 changes the nominal level, where the 88% threshold has no meaning, so it reads "does
    the gap persist" as the gap's interval lying above zero; R8 reads H1 within each class group;
    R12 reads H1 on 2025's final-validated sales. `results/robustness/summary.json` holds the table.
87. **R5 (row-level arm A).** Same frozen settings and window; 20% calibration and a 10% early-
    stopping subset of the fitting rows, both drawn per row from the salt-free `doc_bucket`, so a
    home can sit on both sides; the trend index uses R5's own fitting rows. Only SCP-A and TCP use
    arm A, so only they are rebuilt; arm B, the deciles and the test sales are unchanged. The share
    of calibration sales whose home is also in the fitting rows, their residuals and the quantiles
    are a post-hoc description of the leak, labelled so in RESULTS.md.
88. **R11 (ACS features as joined).** Arms A and B refit with the 22 `acs5_*` columns added to the
    113 whitelisted features, same splits and settings. Models live in `data/models/r11/`, the only
    place the whitelist test admits `acs5_*` inputs; R5's in `data/models/r5/`. Both sit below
    `data/models/`, outside the top-level `origin_*` folders the slow split tests walk. CQR-B,
    MCQR-dec and NCP-B keep the primary quantile and spread models, since R11 is registered for the
    point model. `scripts/05_robustness.py --fit` fitted the 15 models in about 8 minutes.
89. **R4, R8, R12.** R4 rebuilds SCP-A, SCP-B, MCP-dec, TCP and ACI-dec at 80% and 95% with the
    frozen gamma; CQR-B is not run (registered: if time allows; it needs new quantile models). R8
    and R12 use the primary intervals and change only the evaluation groups or sample; R12 keeps
    ACI's updates learned from algorithm-validated sales.
90. **R3, read per Amendment 2.** The full model's SCP-A gap is not below half the basic model's,
    so the first registered fallback does not apply; RESULTS.md shows both gaps, their paired
    difference and both models' point accuracy, without calling either model stronger.
91. **Wiring checks.** `04_evaluate.py` stops if any method's pooled coverage differs from step 3's
    `results/coverage_first.json`; `tests/test_results.py` re-derives every decision in
    `results/headline.json` and the robustness summary from the numbers next to it, checks the
    coarse-interval rule on every headline number and checks that RESULTS.md is exactly what
    `scripts/make_report.py` writes.
92. **RESULTS.md is generated.** `scripts/make_report.py` writes everything between the generated
    markers from `results/*.json` (every estimate with its interval and the keys it reads) and keeps
    the hand-written "Pre-registration" and "Deviations" sections below them. Coverage is shown in %
    with one decimal and differences in points, as registered (section 9). README numbers follow in
    step 5 from the same files.

## 2026-12-09 (corrections to step 4)

A re-check of the step-4 work found the issues below; each entry gives the change and its reason.
`make evaluate`, `make robust` (no refit) and `make report` were rerun; no registered conclusion
changed.

93. **The coarse-block rule covers every H1-H4 readout** (replaces decision 76's
    exemption of yearly values). PREREGISTRATION.md section 6 registers the neighbourhood x year
    check for H1-H4 and section 5 says the primary readouts are pooled and by year, so
    `04_evaluate.py` now passes the coarse scores for every period to the H1 levels, the
    decomposition (by year and by decile), H3 (changes, flag-type parts, flagged shares) and H4
    (cells and contrasts), and applies `reported_ci` to the leave-one-year-out cells
    (`worst_cell` on the coarse draws per year), the between-method differences shown next to H3,
    the H2 width medians and ratios, and the H4 months-since-previous-sale medians (a second
    500-replicate draw, `test/nbhd_year/medians`). `reported_ci` treats an interval narrower than
    1e-9 as a point (medians that take few values), so floating-point noise cannot pick an
    interval. RESULTS.md now shows both intervals wherever the coarse one is reported
    ("60.7% [58.7, 62.7]† (month blocks [59.8, 61.5])"). Almost every by-year interval widens:
    SCP-A's cheapest-decile coverage by 1.84-2.33 times. The check stays registered for H1-H4
    only, so secondary and robustness readouts keep neighbourhood x month intervals; their size
    under neighbourhood x year blocks is recorded instead (`secondary.json` and
    `robustness/summary.json`, `coarse_block_sensitivity`) and stated in "How to read this file":
    for secondary coverage and miss shares the coarse interval is 0.4 to 3.6 times as wide
    (median 1.3; township cells vary most), for the time-shift paired differences 0.9 to 2.2
    (median 1.2), for robustness levels 1.2 to 3.1 (median 1.9) and for robustness changes 0.8 to
    1.5 (median 1.2). These ranges differ a little from a first estimate (1.7-2.9 for levels, about
    1 for differences) because they cover every cell of every secondary table. The block-vs-naive
    sentence adds the coarse interval's ratio to Clopper-Pearson (1.26 to 2.88 for SCP-A's
    deciles). `tests/test_results.py` checks that every H1-H4 number, including each yearly value
    and each leave-one-year-out cell, carries both intervals. The R1 line now points to H3 for the
    coverage of all sales, so one estimate is not shown with two different intervals.
94. **The size of anchoring.** The memorization check follows its registered rule
    ("anchoring supported": +4.5 [+0.7, +8.2] points), but repeat sales whose earlier sale arm A
    never saw still land above SCP-A's interval 45.5% of the time against 15.7% for other sales.
    A post-hoc readout (labelled in `headline.json` and RESULTS.md) now gives, on the same draws,
    calibration-portion minus other sales (+29.8 [+26.3, +33.2] points), fitting-portion minus
    other sales, and the share of the fitting-portion excess that remains when the model never
    saw the earlier sale ((calibration - other) / (fitting - other): 87.0% [76.2, 98.0]). The
    generated wording reads "a small part" only when that share's interval lies above 50% and the
    anchoring share (1 minus it) is below 25%. **Wording rule for every summary of the project:**
    the model *partly* anchors to a home's earlier sale price, or the anchoring clause is paired
    with the stale-characteristics one; the repeat-sale effect is never attributed to anchoring,
    and the phrase "because the model anchors to a home's earlier sale price" is not used.
95. **Recency split, post-hoc.** A new grouping
    (`decile_x_memo_recent`, from `memo` and whether the home's latest validated window sale was in
    July-December of t-1) splits the memorization check: in the cheapest decile the above share is
    63.8% (fitting, N = 792) vs 61.1% (calibration, N = 211) for recent earlier sales and 45.6%
    (N = 2,508) vs 40.3% (N = 635) for older ones; recent minus older is about +18 to +21 points in
    both portions. Time since the earlier sale matters more than whether the model saw it, which
    agrees with the registered months-since-previous-sale readout. It is descriptive and changes no
    registered reading.
96. **Regressivity sentence.** The hard-coded "as the interval misses by decile
    also show" is gone. The PRB sentence is now conditional on both PRB intervals, and a generated,
    method-specific sentence below the miss-direction table lists the deciles where below - above
    is clearly positive or negative (new `below_minus_above` with intervals in `secondary.json`),
    names the methods with the regressive pattern in both end deciles (only CQR-B), and, where
    SCP-A's cheapest decile has more misses above, cites H4's other-sales contrast (other sales
    lean below; repeat sales cause the excess above).
97. **Robustness wording.** R3's line compares the basic model's gap with the
    full model's on the same 500 draws (`R3.json`, `primary_conclusions.H1.gap`). Each variant now
    records `unchanged_by_construction` (methods whose bounds equal the primary run's: CQR-B and
    MCQR-dec in R3 and R11), R11's rule records `refit` per method, and the R3 and R11 lines say
    these two cannot move and count as unchanged in the H2 row; R11 is described as a test of the
    point-model methods. R5 now re-reads H1, H3 and H4 on its SCP-A, and H2 on the primary methods
    with R5's SCP-A and TCP swapped in, as decision 86 asks (all hold). R5's line states, from the
    quantiles and the coverage change, that the row-level split made SCP-A's intervals slightly
    wider (quantile larger in 4 of 5 years, smaller in 2021 by under 0.0001), the opposite of the
    usual leakage expectation, because same-home calibration sales have larger residuals. **The
    common claim that a row-level split "shrinks calibration residuals and makes intervals too
    narrow" is not made for this project**; R5 measured the opposite.
98. **Generated text follows the numbers.** The CQR-B gap phrase (reverses,
    narrows, keeps or closes) comes from its gap's interval; the H2 paragraph has a winner branch;
    the best tier-aware sentence reads `best_tier_aware_method`; the COD and PRB phrases are
    conditional. H3's scale is now read against every pair of methods that cover at least 88% of
    the cheapest decile on validated sales (point estimates; CQR-B, MCP-dec, ACI-dec, NCP-B,
    MCQR-dec; `H3.methods_on_target_in_bottom_decile`): they differ by 0.1 to 2.3 points, against a
    4.2 to 5.5-point change from the evaluation sample. This rule includes NCP-B (90.7%), so the
    range is wider than the 0.1-0.3 first estimated for four methods; the text gives ranges, not
    multiples. A generated clause gives the flag-type parts of SCP-A's change and where the
    circular part (a) ranks (the smallest of the three: -0.6 of -4.2 points).
99. **Registered reporting items that were missing.** The 2025
    cross-check now shows each group's final-label counts (valid / outlier; `secondary.json`,
    `review_2025.final_label_counts`, checked against the group sizes), as Amendment 1, item 5
    registered. The interval-score, time-shift, paired-difference and miss-direction tables now
    name the years, the sample and N. Both are listed in RESULTS.md as corrected departures.
100. **LICENSE** names the copyright holder, in its own commit; this replaces decision 28.
101. **An independent recomputation test.** `tests/test_independent_recompute.py`
     (slow) rebuilds, from `data/intervals` and `data/interim` with plain numpy and pandas only:
     SCP-A's pooled cheapest- and top-decile coverage, H3's cheapest-decile change, ACI-dec's
     worst decile-year (value and cell), H4's primary contrast with the repeat flag recomputed from
     the sale dates, and a from-scratch 500-replicate neighbourhood x month bootstrap interval for
     SCP-A's cheapest decile (within 0.5 points of the reported one). All agree (to 1e-6 for the
     point values).

## 2026-12-10 (step 5: figures, demo and write-up)

### Figures

102. **Figure 1's fonts.** Panel (a) is TikZ in `figures/overview.tex`, with a TikZ
     preamble (Helvetica via `helvet`, sans-serif maths). Panels (b) and (c) are drawn by
     matplotlib's PGF backend through pdflatex with the same preamble, so their text is set by
     the same TeX fonts, and placed with `\includegraphics` in the one standalone figure. The
     `text.usetex` route was not used: it needs the cm-super Type 1 fonts, which are not
     installed. PNGs come from `pdftoppm -r 300`; the 1200 x 630 thumbnail is the whole figure
     scaled onto a white canvas, not a crop, so the panels stay readable together.
103. **Figure 1's counts come from results.** `scripts/06_figures.py` writes
     `figures/overview_numbers.tex` (sales after filters, features, methods, validated test
     sales per year, the target level) from results/*.json, and `tests/test_figures.py` checks
     that the file is what the script writes and that `overview.tex` holds no literal count. Two
     numbers in the design panel are protocol settings, not results: arm A's calibration share
     of homes and arm B's calibration months, read from `configs/default.yaml` (the registered
     settings file).
104. **Reproducible figure files.** pdflatex and the PGF backend stamp dates into PDFs, so
     `SOURCE_DATE_EPOCH` and `FORCE_SOURCE_DATE` are fixed (to 2026-12-10, computed from a
     calendar date so the privacy scan's long-number pattern does not fire on the script) and
     matplotlib's PDF date metadata is dropped; a rerun rewrites identical files.
105. **No second y-axis.** The validated-vs-all plot shows the flagged share by decile in its own
     aligned panel under the coverage panel instead of on a second scale.
106. **Intervals in the plots** are the neighbourhood x month block intervals of
     `results/coverage_grid.json` (the primary block). The coarser neighbourhood x year rule is
     registered for the H1-H4 readouts, which the tables report with both intervals.
107. **Colours.** One shared style (`src/avmcp/plotting.py`) with a categorical palette checked
     for colour-vision separation and contrast (light: #257de0, #f47230, #00b894). The demo's
     dark mode uses darker steps of the same hues (#338ced, #e76624, #00a888), checked against
     its dark background, not an automatic inversion.
108. **Result plots.** Coverage by test year, validated vs all sales, township coverage, miss
     direction by decile (split by repeat-sale status) and the optional income-quintile plot.
     The miss-direction plot needed decile x repeat-sale shares, which `04_evaluate.py` now
     writes to `secondary.json` (`miss_direction_by_decile_and_repeat_pooled`, commit fd5a575);
     no registered readout changed. `point_metrics.json` gained `feature_counts` (commit
     e58629a) so the README cites the feature counts from results.

### Demo

109. **Chart library.** Chart.js 4.6.3, the UMD build, taken from the release tarball on the
     project's GitHub release page. That tarball's bytes differ from the npm registry's, so the
     npm tarball was fetched too and checked against its published integrity hash; the extracted
     UMD file and license are byte-identical in both. `docs/vendor/README.md` records the source and the
     SHA-256 of the two vendored files, and `tests/test_demo.py` checks them.
110. **Coverage tab.** Validated test sales only, copied from `results/coverage_grid.json` with
     its month-block intervals. Groups with fewer than 300 test sales in the period are hidden
     and counted (the project's rule; the same minimum as the worst-group readouts,
     `min_group_for_worst`, which a test keeps equal). Townships are listed by name; more than 12
     groups switch the chart to horizontal bars.
111. **Typical-home profiles.** For each of the 38 townships, building size and year built at the
     25th, 50th and 75th percentiles of the township's validated single-family sales in the 2025
     origin's training window (2021-2024; 2024 alone would leave a township with 77 sales,
     below the 300-sale principle), and every other model feature at the median (numbers) or
     mode (categories) of the same sales. Size is rounded to 10 square feet and year built to
     the year. The profiles are scored with the 2025 models as sales on 2025-07-01, exactly as
     test sales are scored (time frozen at the window's end, plus the trend correction for the
     months after it), and ACI-dec uses its July quantile. The export reproduces the saved 2025 predictions from the same scoring path (to
     1e-9) and the saved 2025 interval bounds from the demo's interval rules (to 1e-5) before it
     writes anything. The page shows arm B's point value (the reference model) and notes arm A's,
     with dollars rounded to the nearest $1,000.
112. **Demo privacy checks.** Fast: `docs/data` holds only the two files, every coverage row has
     at least 300 test sales and only aggregate keys, and the profiles are exactly the 342
     township x size x age combinations with no sale-level field. Slow: the profiles are rebuilt
     from `data/interim` with the export's own code, their sizes and years must equal the
     published ones, and no row of the 2026 file (filtered or not) may equal a profile on every
     non-calendar feature. `.gitignore` keeps ignoring `data/` everywhere except `docs/data/`.
113. **Checks without a browser.** `node --check` on the scripts, every file the page fetches
     exists and parses, and for three coverage and three profile selections the values the page
     would display (its own exported view functions, run in Node) equal a Python recomputation
     from the JSON, formatted with JavaScript's rounding rules.

### README and write-up

114. **README.md is generated like RESULTS.md.** `scripts/make_report.py` writes everything from
     the title to the repo map; the hand-written "Design decisions" and "Attribution and license"
     sections are kept and hold no numbers. Every number is handed out by a `Trace` that records
     its results file, key and formatter, and `tests/test_readme.py` re-reads each one with its
     own lookup, checks that nothing else in the README is a number (apart from names such as
     H1-H4, R1-R12 and script names), checks the README's section order and the links, and rules
     out wording that decisions 94 and 97 forbid.
115. **README content choices.** The one-sentence result uses point estimates; the tables right
     below give every estimate with its interval. Figure 1 follows the headline tables, in the
     planned order. The H4 reading uses decision 94's rule ("partly anchors", "a small part" only
     when the post-hoc share's interval lies above 50% and anchoring's share is below 25%).
     Runtimes come from `results/runtime.json` with the untimed steps named; the demo's
     minimum group size is cited from `results/coverage_grid.json`.
116. **MODEL_CARD.md and DATA.md.** The model card gains a generated interval-results block and
     a generated ethics answer (both from `results/headline.json`); DATA.md gains the test years'
     ACS vintage shares (`results/secondary.json`) and a section on the demo data. `make report`
     now regenerates RESULTS.md, README.md, MODEL_CARD.md and DATA.md.

## 2026-12-10 (step 6: optional robustness and reproduction)

### Optional robustness checks

117. **Which optional checks ran, and in what order.** Step 6 ran only the optional checks
     estimated at under about an hour of compute each, in the order R6, R10, R9, and left R7 and
     the stretch methods until everything else was done. R7 re-runs the whole pipeline on the
     2025-vintage file and was estimated at about half a day of compute before the pipeline was
     timed (the full `make all` later took 70.1 minutes, `results/reproduce.json`), so it was not
     run; the stretch methods (WCP-oracle, CC) were not built, nor the optional MCP-twp, because
     the step's remaining work (the fresh-clone run, the final check of the write-up) came first. CQR-B in R4 stays unrun
     (registered: if time allows). The registered order was R6, R7, R9, R10, so this is a deviation,
     listed in RESULTS.md with its reason. The new models of the three checks took about 32 minutes
     to fit in all (132-499 s per origin; the checks themselves run in seconds), so each check
     stayed under an hour.
118. **R6: three other calibration splits for arm A.** Seeds 1-3 draw arm A's 20% PIN-grouped
     calibration homes with the registered seed and their own purpose string
     (`r6_seed<k>/arm_a_calibration/<t>`) from the salt-free PIN buckets, as Amendment 1 (item 6)
     anticipated. Only the calibration draw changes: the 10% early-stopping subset keeps its
     primary draw among the (new) fitting homes. Arm A is refit per seed and origin with the frozen
     settings and its own trend index; SCP-A and TCP are rebuilt; arm B, the deciles and the test
     sales stay the primary ones. A conclusion holds under R6 when it holds under all three seeds,
     with H2 re-read on the primary methods with each seed's SCP-A and TCP swapped in (as R5). R6
     also re-reads H4's memorization check under each seed, since its groups (fitting vs
     calibration portion) are defined by the split; it is read on the 500 robustness draws next to
     the primary split on the same draws, and labelled as not registered. `summary_optional.json`
     counts a seed's memorization reading as holding when its decision equals the primary split's.
119. **R9: the one-year-lagged IHS index.** The registered key is (tract, year). The lag of a sale
     in year y is the median `other_ihs_avg_year_index` over the 2026 file's rows in the same census
     tract and year y-1 (in 2017-2020, 99.98% of tract-years have one value; DATA.md section 8).
     Where the tract has no rows in y-1 (tract IDs new in that year: 54 in 2020, at most 17 in any
     other year), the median over the five nearest y-1 sales by state-plane coordinates stands in;
     sales of 2017, the file's first year, have no value, which LightGBM treats as missing. The
     index comes from the 2026 file only: the 2025 file's values differ for every shared tract-year
     (the series was revised between releases), so mixing files would put two vintages into one
     input. The 2026 values for earlier years include those revisions, small for 2017-2023 and about
     five index points for 2024, so the 2025 origin's test sales see a revised 2024 value: mild
     look-ahead, stated in RESULTS.md with the sizes (`R9.json`, `index_revisions`). Both arms'
     point models are refit with `ihs_index_lag1` added; CQR-B and MCQR-dec keep the primary
     quantile models and NCP-B the primary sigma-hat (as R11). The whitelist test admits the derived
     input for models under `data/models/r9/` only.
120. **R10: all prior years as the window.** Every origin's window starts on 1 January 2017, the
     file's first sale year, instead of 1 January of t-4; arm A's PIN-grouped split and
     early-stopping draw and arm B's dates are otherwise the primary ones, so arm A's calibration
     set grows with the window. Every model the interval methods use is refit (both arms' point
     models, the CQR quantile models and sigma-hat with its three cross-fitting folds) with the
     frozen settings, not retuned for the longer window. The 2021 window already starts in 2017,
     so R10's 2021 models are the primary ones (the script asserts that the masks are equal and
     reuses them). The deciles stay the primary reference, which no variant may swap.
121. **Point accuracy for R9 and R10.** Both checks change the point model, so each also reports
     the next-year RMSE of log price on validated test sales (trend-corrected predictions, pooled
     and by year) against the primary models. This readout is not registered and is labelled
     post-hoc.
122. **Files and make targets.** The optional checks write `R6.json`, `R10.json`, `R9.json` and
     `summary_optional.json`; `summary.json` keeps the must-have checks only and is written exactly
     as before (checked: every must-have results file is byte-identical after the change). `make
     all` sets ROBUST=all (a target-specific variable, so `make all ROBUST=must` still works) and
     `make robust` passes the tier to the fitting step too. RESULTS.md and the README show the
     optional rows when `summary_optional.json` exists and "not run" otherwise.

### Reproduction

123. **Fresh-clone run.** `scripts/reproduce.py run DIR` clones the committed HEAD, then runs
     `make setup` and each prerequisite of `make all` in order (with ROBUST=all, as `make all`
     sets), timing each step; the clone has no `data/`, so `make data` downloads the pinned files
     again, and it draws a new `.salt`, which the salt-free splits must survive. `compare` checks
     that every tracked results file was rewritten by the run and equals the cloned commit's byte
     for byte, except `results/runtime.json` (wall-clock times); it writes
     `results/reproduce.json` (commit, date, machine, step times, comparison) and copies the run's
     `runtime.json`, so the README's timings and the comparison describe one run. The clone's
     location is not recorded.

### Reporting and the final check

124. **How R6's memorization readings are reported.** Under calibration seed 1 the memorization
     check reads "inconclusive" (fitting minus calibration +3.6 [-0.2, +7.4] points on the 500
     robustness draws); under the primary split and seeds 2 and 3 it reads "anchoring supported".
     The README keeps the registered reading of the primary split with decision 94's wording
     ("partly anchors") and says, in the paragraph after H4, that the reading depends on the split,
     with the range of the difference (+3.6 to +8.4 points) and of the post-hoc share of the excess
     that remains when the model never saw the earlier sale (76.2% to 89.4%). That share stays high
     under every split while the anchoring reading does not, so summaries lead with it and do not
     present anchoring as a finding on its own.
125. **Final check of the write-up (step 6).** README.md, RESULTS.md, MODEL_CARD.md, DATA.md, the figure
     captions and the demo text were read against `results/`. Changes: DATA.md's step-1 note
     expected the tract redraw to affect 2021 sales, but the new tract IDs appear among 2020 sales
     (54 IDs, 1,913 sales; `R9.json`, `new_tract_ids`), and it now says what R9 did; the README's
     "the optional R6 would add some" became R6's measured spread; PREREGISTRATION.md section 1
     reserves the 2025 file for R7, so R9's post-hoc use of it (the index-revision comparison) is
     listed with the deviation in RESULTS.md. No number was found that does not trace to a results
     key; the generated texts were already checked by the tests.
126. **Fresh-clone result.** The clone of commit `fcc8ba6` ran `make setup` and every step of
     `make all` (ROBUST=all) in 4,729.8 s, 78.8 minutes (`results/reproduce.json`). All 25 tracked
     results files equal the committed ones byte for byte apart from `results/runtime.json`, and
     the only other tracked file the run changed was the README's timing table: the figures, the
     demo data, RESULTS.md, MODEL_CARD.md and DATA.md came out identical. The first comparison
     listed a file "EADME.md": `git status --porcelain` output was stripped before parsing, which
     cut the first line's status column; `scripts/reproduce.py` now keeps it, and the rerun
     comparison is the one recorded. The commits after `fcc8ba6` change only documentation and the
     scripts that write the README and the comparison, so the run stands for the committed results.
     The clone was deleted afterwards. Superseded by decision 135: `results/reproduce.json` now
     records the later run (4206.6 s, 70.1 minutes).

## 2026-12-10 (corrections to the results and write-up)

A second re-check, of the results and the write-up, found the issues below; each entry gives
the change and its reason.

127. **Yearly values for every H1-H4 readout.** PREREGISTRATION.md section 5 reads every primary
     readout pooled and by year, section 6 shows the yearly values, and Amendment 1 (item 2) has
     H4 report both groups' coverage and miss directions under both definitions, pooled and by
     year. RESULTS.md showed by year only H1's end deciles and gap. H1's decomposition, H3's
     changes and flag-type parts and H4's cells and contrasts were already computed by year;
     `scripts/04_evaluate.py` now also writes, on the same draws and with both block intervals,
     the memorization check and the months since the previous sale by year, H3's per-year records
     and between-method differences (`by_year` keys) and, for each H2 method, its worst decile in
     each year (the interval of the per-replicate minimum over that year's ten deciles) and the 50
     decile-year cells the rule reads (`worst_decile_by_year`, `decile_years`). Every earlier value
     of `results/headline.json` is unchanged (compared key by key) and the other results files are
     byte-identical. RESULTS.md shows all of them; "How to read this file" names the readouts that
     are defined over the five years together (H2's worst decile-year, pooled widths and fallback
     comparison), whose yearly view is the worst decile per year and the leave-one-year-out check.
     The registered rules applied to a single year (H3's framing, the memorization reading) only
     describe that year; the registered decisions stay the pooled ones. The README adds a by-year
     clause to each hypothesis, and two pooled statements now carry their yearly qualification:
     H3's change is larger than every difference between the on-target methods in three of the
     five years (2025 by less than a tenth of a point; not 2023 or 2024), and the memorization
     difference has an interval above zero in two of the five years. RESULTS.md's miss-direction
     sentence notes that the other sales lean above the interval in 2021 and neither way clearly in
     2024. A reporting correction, so PREREGISTRATION.md is unchanged; RESULTS.md lists it with the
     corrected departures.
128. **The H1 decomposition in the README.** The paragraph quoted the in-window coverage and the
     30.5/2.2 split right after the table's reference-decile coverage (60.7%), but the
     decomposition groups sales by arm A's own deciles, so 30.5 + 2.2 did not add up to 90 - 60.7.
     The README now gives the decomposition's own next-year coverage (57.3%) and shortfall (+32.7
     points) first and says why they differ from the table. The decomposition tables in RESULTS.md
     name N for both evaluations (new keys `n_in_window` and `n_next_year`).
129. **H2: the cost in the cheapest decile, and how systematic the failure is.** The README's H2
     table gains each method's cheapest-decile median width relative to SCP-A's
     (`bottom_decile_width_ratio_to_scp_a`, 1.842 to 1.901 for the five methods that cover the
     cheapest decile pooled), with one sentence, and the Figure 1 caption gives ACI-dec's 1.842
     next to its overall 0.706: the methods that cover the cheapest tier are narrower overall but
     nearly twice as wide as SCP-A there. A descriptive count, not registered
     (`decile_years_below_threshold`), gives how many of each method's 50 decile-years are below
     88% and in how many the interval lies wholly below it, for the reported and the month-block
     interval (the README quotes the reported counts, as it shows reported intervals). The five
     methods are below 88% in 19 to 24 of their 50 decile-years, so the failure is not one bad
     cell.
130. **README intervals: the reported one only.** Rows with a † showed two intervals, which made
     the README's tables hard to read. The README now shows the reported interval with its † and
     says that RESULTS.md gives both; RESULTS.md keeps both, as registered.
131. **Figures: neighbourhood x month intervals everywhere.** Decision 106 says the plots draw
     month-block intervals, but panel (c) drew the reported intervals, the flagged-share bars of
     `validated_vs_all` used the reported interval from `headline.json`, and panel (b)'s note
     quoted the reported gap interval next to month-block bands. Every interval drawn or quoted in
     a figure is now the month-block one (`ci_nbhd_month` for numbers from `headline.json`); the
     script's docstring and the README's caption say so, and that the reported neighbourhood x
     year interval is wider where a † marks it.
132. **Figure 1 layout.** In panel (c) the tier-aware methods overlapped (ACI-dec, MCP-dec and
     NCP-B within about a marker of each other). A zoomed view inside the panel now shows the five
     methods with their whiskers and labels; the main axes mark the zoomed region with connector
     lines and start at 60% width so the zoomed view's tick labels clear it. Panel (a)'s rows are
     0.50 cm apart instead of 0.57, which trims the figure from 12.6 to 12.3 cm. Reaching 11 cm
     would need a new layout for panel (a) (its legend fixes the height of the staircase's empty
     corner) or shorter panels (b) and (c), where the zoomed view would no longer be legible, so
     the trim stops there.
133. **Smaller wording fixes.** R9's index revisions were summarised by the largest absolute
     median signed difference and printed as "at most 0.10" when it was 0.1045; RESULTS.md now
     gives the median absolute difference by year (0.09 to 0.17 index points for 2017-2023, 4.99
     for 2024). The note on intervals that collapse to a point now covers MCP-dec (one width per
     decile and year) and ratio intervals that end at the estimate, in the README and RESULTS.md. A
     README limitation says the 113-feature model barely beats the 25-feature one a year ahead
     (RMSE of log price 0.300 vs 0.304 for arm A; median absolute percentage error 14.9% vs
     14.8%). The 740 reviewed sales are named by their label, `Major Characteristic Change`, with
     what it covers in the analyst's answers (DATA.md section 6). The demo's chart caption says
     the tick is the point model's estimate and that CQR-B's and MCQR-dec's intervals, built from
     quantile models, are not centred on it and can leave it out (one of the 342 profiles does).
     DATA.md says that the 300-sale minimum is a reliability rule, not a privacy one, and that the
     results files give shares only for cells with at least 30 sales (checked: no record with
     fewer carries a share).
134. **Not changed: the commit author identity,** which stays as recorded.
135. **The fresh-clone run, repeated after these corrections.** The README's account of the
     fresh-clone run (decision 126, commit fcc8ba6) said that every results file of that run
     equals the committed one. These corrections added by-year records to
     `results/headline.json` and redrew Figure 1 and `figures/validated_vs_all`, so until the run
     was repeated the README said which results had changed after it (`CHANGED_AFTER_RUN` in
     `scripts/make_report.py`; the note drops out once `results/reproduce.json` records a later
     commit). A first repeat, of 0cc3d54, was stopped during `make robust`. The full repeat ran on
     a fresh clone of 2df4612 (these corrections, the wording of b781eed and decision 136) on
     2026-12-10: `make setup` and every step of `make all` (ROBUST=all) took 4206.6 s, 70.1
     minutes (`results/reproduce.json`). All 25 results files the pipeline writes equal the
     committed ones byte for byte apart from `results/runtime.json`, and no other tracked file
     changed: the figures, the demo data, README.md, RESULTS.md, MODEL_CARD.md and DATA.md came
     out identical. The README now names that commit, with no note. The commits after 2df4612
     record the run (`results/reproduce.json`, `results/runtime.json`, the README's Reproduce
     section, this entry and PLAN.md) and change no code. The clone was deleted afterwards.
136. **The fresh-clone comparison skips its own record.** `results/reproduce.json` is tracked
     since c132a22, so a fresh clone has it, but `make all` never writes it: `scripts/reproduce.py
     compare` would have listed it as a results file the run did not write, and the README's
     sentence for that case would have named no file. `compare` now skips it (key `skipped`), the
     comparison itself is a function that writes nothing, and the README lists differing files and
     files the run did not write under separate labels. `tests/test_reproduce.py` checks both on a
     small synthetic clone, including the first `git status` line that decision 126 fixed. Found
     before the repeat run of decision 135, which uses this version.

## 2026-12-19 (wording and presentation)

137. **Wording only.** Note strings in `results/*.json` and the write-up were reworded: plan steps
     are named, and the bootstrap note cites PREREGISTRATION.md section 6. The strings were
     changed in the scripts that write them, and `make intervals evaluate` and
     `scripts/05_robustness.py --tier all` (no refit) rewrote the results files; compared key by
     key with the committed files, only the note, reason, disclosure, rule and amendment-description (`what`) texts changed, and
     `results/runtime.json` keeps the fresh-clone run's timings. No value, rule or threshold
     changed, and `results/reproduce.json` still records the earlier fresh-clone run, as the
     README says. The machine descriptions in `results/reproduce.json` and `results/runtime.json`,
     which no pipeline step rewrites, were shortened by hand (no number changed). Figure 1 and the
     demo page say that each test year has two point models, one per calibration arm; panel (c)
     calls ACI-dec the closest method, not the best, since none qualifies; and panel (b)'s note
     gives the gap without the month-block interval, which differed from the wider one the README
     reports. The demo notes say where the README reports the wider interval, and
     `docs/prior_work.md` section 6 lists the source paper of each interval method.
138. **README order.** Figure 1 and Why it matters now come before the headline tables, and the
     opening states the question, the answer and a link to the live demo, so a reader on GitHub
     sees the result, the figure and the reason on the first screen. The method abbreviations are
     spelled out before the first table, and the opening gives the tier-aware method's width cost
     in the cheapest tier next to its coverage. This replaces decision 115's placement of Figure 1;
     its other choices stand.

## 2026-12-22 (README for a general reader)

139. **README for a general reader.** The README now opens for a reader who may not know machine
     learning: a plain title, four sentences (the question, what I did, the main result and why
     it matters), the links, Figure 1 with a one-line caption, four findings in plain words with
     rounded numbers, and the note that this is research code, not a valuation. How it works (the
     pipeline in plain steps and the tools), Run it (three commands and the fresh-clone run in one
     sentence) and Results in more detail (each hypothesis with its exact numbers) follow. The
     earlier technical sections keep their content but are folded into `<details>` blocks under
     those three sections, so every traced number stays in the README and `tests/test_readme.py`
     still re-reads them all; Figure 1's full caption heads the folded headline results. The
     rounded numbers come from results keys like every other number, through four new formatters
     (`thousand`, `minutes`, `more`, `head`). The hand-written sections are now Design decisions,
     Data and license (formerly Attribution and license) and Author. The test's expected outline
     lists the new headings and the folded sections' summary lines; its other checks are
     unchanged. Decision 94's reading of the memorization check now comes from one helper, which
     the opening and the H4 section share. This replaces decision 138's order; no value changed.
