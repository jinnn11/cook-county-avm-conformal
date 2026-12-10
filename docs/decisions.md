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
28. **LICENSE holder** uses the name in the repo's git identity.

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
