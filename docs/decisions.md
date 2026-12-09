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
