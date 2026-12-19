# Pre-registration

**Project:** honest price intervals for a home-valuation model: tier-aware conformal prediction on
Cook County sales, tested time-forward on 2021-2025.

**Registered:** 2026-12-09, before any model is fitted and before `scripts/04_evaluate.py` exists.
The commit that adds this file is recorded in `RESULTS.md`. Settings referred to below live in
`configs/default.yaml` and `configs/features.yaml` as of commit `fe0e66a`.

**What was known when this was written.** A rough feasibility pilot and a spot check on the
2021-2025 sales, both run while the project was planned (simple gradient-boosting models, no
tuning, no bootstrap), suggested that split-conformal intervals with about 90% overall
coverage covered roughly 60% of next-year sales in the cheapest predicted-price decile, that static
tier-aware methods fell short of 88% in some decile-years, and that resales behaved differently
from first-time sales. Those numbers are not results of this project and will not be cited. In
its first step (the data layer) the project computed only data-contract facts for the test years (row counts, flag counts and
the contract's yearly medians; DATA.md). No model has been fitted on any year, and no residual,
interval or coverage has been computed.

---

## 1. Data and samples

- **Source:** the CCAO residential training data for assessment year 2026 (final run), pinned by
  ETag and S3 versionId (DATA.md section 1). The 2025-vintage file is used only in optional R7.
- **Filtered sample:** classes with at least 1,000 rows; single-card, non-prorated parcels
  (DATA.md section 3).
- **Validation flag:** the algorithmic flag, "any price reason in `sv_outlier_reason1-3`", in
  every year. A sale is *validated* when the flag is 0.
- **Training and calibration** use validated sales only. **Test evaluation** is primary on
  validated sales and repeated on all filtered sales (H3, R1). 2025 is also scored under the final,
  human-reviewed flag (R12).
- **Features:** the 113 whitelisted columns of `configs/features.yaml`. Excluded columns (ACS,
  assessed values, the sale-year IHS index, `char_recent_renovation`, `meta_cdu`, `sv_*`, owner
  status and others) never enter a primary model; tests assert this on every saved model.
- **Target:** log sale price. Dollar intervals are `[exp(lower), exp(upper)]`.

## 2. Protocol

### 2.1 Rolling origin

For each test year t in 2021, 2022, 2023, 2024 and 2025:

- **Training window:** validated sales from 1 January of t-4 to 31 December of t-1.
- **Arm A (the standard "random holdout"):** split the window by hashed PIN; a random 80% of PINs
  fit the model and 20% calibrate. Early stopping uses a PIN-grouped random 10% of the fitting
  portion. The same home is never in both the fitting and the calibration portion.
- **Arm B (time-ordered):** fit on 1 January of t-4 to 30 June of t-1; calibrate on 1 July to
  31 December of t-1. Early stopping uses the last three months of the fitting window.
- **Early stopping** picks the number of boosting rounds (patience 100, at most 5,000); the model
  is then refit on the whole fitting portion with that number of rounds.
- **Test set:** all filtered sales of year t.

### 2.2 Tuning origin (2020), never reported

- Window 2017-2019. Arm B fits January 2017 to June 2019 (early stopping on April-June 2019) and
  calibrates on July-December 2019; 2020 plays the role of the test year.
- **LightGBM grid** (32 configurations): `num_leaves` {63, 255}, `learning_rate` {0.03, 0.05},
  `min_data_in_leaf` {20, 100}, `feature_fraction` {0.7, 1.0}, `lambda_l2` {0, 10}. If the grid
  runs past two hours, `learning_rate` is fixed at 0.05 (16 fits) and that is reported.
  **Selection rule:** the lowest RMSE of log price on validated July-December 2019 sales, using
  forward predictions (time frozen at 30 June 2019 plus the trend correction of section 2.3).
- **ACI step size** gamma in {0.05, 0.1, 0.2} and **TCP decay** rho in {0.90, 0.95, 0.98} are chosen
  on validated 2020 sales by the H2 rule: among the values whose worst-decile coverage in 2020 is at
  least 88%, take the one with the smallest median relative width; if none reaches 88%, take the one
  with the highest worst-decile coverage (ties go to the narrower).
- The sigma-hat model settings (section 3) are fixed in advance, not tuned.
- After this origin everything is frozen. No test-year data (2021-2025) is used for tuning, trend
  fitting, gamma or rho, or group cut points.

### 2.3 Point model and trend correction

- LightGBM regression (L2) on log price with native categorical handling; one frozen
  hyperparameter set for every origin, arm and model type (quantile and sigma-hat models reuse it
  with their own objective).
- **Time:** trees cannot extrapolate `time_sale_day`. Every forward prediction (a sale after the
  end of the model's fitting window) sets `time_sale_day` to the last day of the fitting window.
  The other calendar features (month, quarter, day of year, day of month, day of week, post-COVID)
  take their actual values, which are known when a value is requested.
- **Trend correction:** for fitting-portion sales in the last 24 months of the fitting window,
  compute the model's own time effect `yhat(x, actual sale day) - yhat(x, window-end day)`, take the
  monthly median and fit a Theil-Sen slope across months. Add
  `slope x max(0, months after the window end)` to every prediction. In-window rows (arm A's
  calibration set) get zero; arm B's calibration half-year gets 0-6 months; test sales get up to 18
  months. The raw monthly-median-price slope is reported next to it as a check.
- **Basic model (R3):** the same LightGBM settings on the 25 features in
  `configs/features.yaml` (`basic_model`).

### 2.4 What may be fit on what

| Object | Fit on | Never sees |
|---|---|---|
| Point model | fitting portion | calibration or test prices |
| Trend correction | the point model's time effect in the last 24 months of the fitting portion | calibration or test prices |
| sigma-hat(x) for NCP | out-of-fold absolute residuals from 3 PIN-grouped folds inside arm B's fitting portion | calibration or test |
| Quantile models for CQR (0.05, 0.95) | arm B's fitting portion | calibration or test |
| Conformal quantiles | the calibration set | test prices |
| Price-decile cut points | arm B's trend-corrected predictions on arm B's calibration set (July-December of t-1) | test |
| Income-quintile groups | tract median household income from one fixed vintage (ACS 5-year 2019, from the 2019 rows of each tract; nearest available vintage for tracts without a 2019 sale); cut points over tracts weighted by training-window sales | test |
| TCP weights | arm A's calibration residuals, by sale month | test |
| ACI updates | test-year sales already observed, monthly, with a one-month reporting lag | future months |
| WCP-oracle density ratio (stretch) | calibration features vs features of homes sold in year t (no prices) | any price |

### 2.5 Leakage guards (asserted in tests)

PIN sets disjoint in arm A; arm B fitting dates < calibration dates < test dates; no excluded
column in any model's `feature_name_`; no `acs5_*` column outside R11; zero trend correction for
in-window rows; one validation-flag definition in all years (the algorithmic flag reproduces
`sv_is_outlier` on every unreviewed row); the data pins checked before every fetch.

## 3. Interval methods

All in log space at alpha = 0.10 (90% nominal). yhat is the trend-corrected prediction. For a
calibration set of n scores, q is the ceil((n+1)(1-alpha))-th smallest score (infinite if that
index exceeds n).

| ID | Method | Construction | Calibration | Tier | H2-eligible |
|---|---|---|---|---|---|
| SCP-A | Split conformal, the "standard" | score abs(y - yhat_A); interval yhat_A +/- q | arm A | must | yes |
| SCP-B | Split conformal | same, with arm B's model | arm B | must | yes |
| CQR-B | Conformalized quantile regression | LightGBM quantile models at 0.05 and 0.95 (re-sorted if they cross); score max(qlo - y, y - qhi); interval [qlo - q, qhi + q] | arm B | must | yes |
| MCP-dec | Mondrian by predicted-price decile | SCP-B scores with a separate q per decile | arm B | must | yes |
| ACI-dec | MCP-dec plus adaptive conformal inference | per decile, alpha starts at 0.10 for January and February; from March, alpha(m) = clip(alpha(m-1) + gamma x (0.10 - miss rate of month m-2), 0.005, 0.5), using that decile's validated test sales; the month's q is MCP-dec's per-decile quantile at level 1 - alpha(m); no update for a decile-month without sales | arm B | must | yes |
| TCP | Time-decay weighted conformal (Barber et al. 2023) | arm A's calibration scores weighted rho^k, where k is the number of whole months from the sale's month to December of t-1; the test point has weight 1; q is the smallest score whose weighted share (out of the total weight plus 1) reaches 1 - alpha; interval yhat_A +/- q | arm A | must | yes |
| NCP-B | Normalized conformal | score abs(y - yhat) / sigma-hat(x); sigma-hat is a LightGBM L2 regression of the out-of-fold absolute residuals, floored at its 1st percentile on the fitting portion | arm B | next | yes |
| MCQR-dec | Mondrian CQR | CQR scores with a separate q per decile | arm B | next | yes |
| MCP-twp | Mondrian by township | SCP-B scores with a separate q per township; townships with fewer than 200 calibration sales pooled | arm B | optional | yes |
| WCP-oracle | Weighted conformal under covariate shift | density ratio from a LightGBM classifier of calibration vs sold-in-year-t features, weights clipped at the 99th percentile; an oracle, because which homes will sell is not known in advance | arm B | stretch | **no** |
| CC | Conditional conformal (Gibbs, Cherian & Candès 2025) | function class: intercept plus indicators for decile, township and income quintile | arm B | stretch | yes |

A method is an H2 candidate only if it was built for all five test years. TCP adapts to a changing
residual spread inside the window, not to forward-extrapolation error; ACI and arm-B calibration
address forward error. Comparisons say so.

## 4. Groups and metrics

### 4.1 Groups

- **Predicted-price decile** (the price tiers): one reference prediction for every method, arm B's
  trend-corrected yhat, with cut points from arm B's calibration predictions. SCP-A and TCP are
  centred on arm A's yhat but grouped by this reference, so paired comparisons line up. Test-year
  deciles can be unequal in size; that is part of the market shift.
- Township (38); tract income quintile (section 2.4); class group: single-family and townhome
  (202-210, 234, 278, 295) vs small multi-unit (211, 212); validated vs flagged, and flag type
  (a, b, c; DATA.md section 5); repeat-sale status (H4).
- **Minimum group size:** worst-group statistics use only groups with at least 300 test sales in
  the sample being summarised (pooled counts for pooled numbers, yearly counts for yearly numbers).
  The demo hides groups below 300.

### 4.2 Metrics

- **Coverage:** the share of test sales whose log price falls inside the interval. **Pooled**
  coverage is computed over all test sales of 2021-2025 together (each sale counts once), and the
  five yearly values are always shown next to it.
- **Worst-group coverage** over deciles, over townships with at least 300 test sales, and over
  income quintiles. **Coverage gap:** top-decile minus bottom-decile coverage.
- **One-sided misses:** shares below the interval (over-valued, the regressivity direction) and
  above it (under-valued).
- **Width:** median log width; median relative dollar width `(exp(u) - exp(l)) / exp(yhat)`; ratio
  to SCP-A overall and in the bottom decile.
- **Interval score** (Gneiting & Raftery 2007) in log space at alpha = 0.10.
- **Point metrics:** RMSE and MAE of log price, R-squared, MdAPE in dollars; ratio-study COD, PRD,
  PRB and, new in the IAAO's 2026 standard, the VEI, by test year and by decile (ratio = predicted
  value / sale price). They are compared with the ranges of the IAAO *Standard on Ratio Studies*
  approved in September 2026 (docs/prior_work.md); if COD exceeds 15 this is said plainly. These are
  next-year forecasts with the time feature frozen, which is harder than the CCAO's own evaluation.

## 5. Hypotheses, primary readouts and decision rules

The threshold is **88%** coverage. All primary readouts use validated test sales of 2021-2025,
pooled and by year, with 95% paired block-bootstrap intervals (section 6).

### H1: the coverage gap

- **Readouts:** SCP-A coverage in the bottom and top predicted-price deciles and their gap; the
  same for CQR-B, so the finding does not rest on a constant-width baseline alone.
- **Decomposition:** for SCP-A only, group by arm A's own yhat, with cut points from arm A's
  calibration predictions, in both evaluations. In-window coverage: split arm A's calibration PINs
  in half, calibrate on one half and score the other, swap and average. Next-year coverage: arm A's
  intervals on the test years. Bottom-decile shortfall = 0.90 - next-year coverage, split into a
  market-movement part (in-window minus next-year) and a tier-heteroscedasticity part
  (0.90 - in-window). The in-window rows are resampled by the same block scheme within the window,
  independently of the test draws.
- **Decision:** H1 is supported if pooled bottom-decile SCP-A coverage is below 88% and the 95% CI
  of the top-minus-bottom gap excludes zero. Otherwise the fallbacks in section 8 apply.

### H2: the cost of honesty

- **Rule:** among H2-eligible methods, the winner is the one with the smallest pooled median
  relative width whose coverage point estimate is at least 88% in every predicted-price decile in
  all five test years (ties: higher worst decile-year coverage). Report its width relative to SCP-A
  overall and in the bottom decile.
- **Leave-one-year-out check:** for each test year, apply the same rule to the other four years
  (if no method qualifies on those four, take the method with the highest worst decile-year
  coverage there, ties to the narrower), then score that choice on the held-out year. Report the
  five held-out worst-decile coverages. Only these held-out numbers may support a claim such as
  "kept every decile at or above Z%".
- **If no method qualifies,** report every method's worst decile-year coverage and width and say
  so; that is a result, not a failure.

### H3: the evaluation sample

- **Readouts:** the change in bottom-decile and overall coverage when the test set adds the sales
  the algorithmic flag marks (pooled 2021-2025), for SCP-A, CQR-B, MCP-dec and the H2 winner; 2025
  also under the final flag.
- **Decomposition:** the change from adding each flag group alone to the validated sales: (a) price
  reasons only (the purely circular part), (b) price plus a non-market reason, (c) price plus only
  "Non-person sale" or "Statistical Anomaly".
- **Also:** the flagged share by predicted-price decile (the true-price version is mechanically
  U-shaped, because flags are defined on price).
- **Framing rule:** H3 is reported next to the coverage differences between methods. If the 95% CI
  of the bottom-decile change includes zero, it is reported as no detectable effect.

### H4: the repeat-sale effect

Disclosed: the planning-stage spot check motivated this hypothesis; it is registered here for the full
pipeline.

- **Groups,** in the bottom predicted-price decile: test sales whose hashed PIN has a validated
  sale in the training window (the only sales the model can learn from) vs all other test sales.
  The "any earlier filtered sale" definition is reported as well.
- **Primary contrast:** the above-interval miss share of repeat sales minus that of the other
  sales, for SCP-A (also reported for CQR-B and the H2 winner). **H4 replicates** if its 95% CI lies
  above zero. Secondary: for the other sales, the below-interval share minus the above-interval
  share (the opposite-direction pattern).
- **Memorization check (arm A natural experiment):** among repeat-sold homes in the bottom decile,
  compare the above-interval share of homes whose PIN was in arm A's fitting portion (the model saw
  the earlier sale) with homes whose PIN was in arm A's calibration portion (it did not); also
  across all deciles. Anchoring to the earlier price is supported if the 95% CI of the difference
  (fitting minus calibration) lies above zero; the groups "look alike", favouring stale
  characteristics, if the CI lies inside +/-5 points; otherwise the check is inconclusive and no
  causal clause is used.
- **Also:** time since the previous sale for sales above the interval vs inside it.

### Secondary readouts (descriptive)

Coverage by township and by income quintile for SCP-A and the best tier-aware method, with
worst-group values; miss direction by decile for every method; time shift (arm A vs B, trend on vs
off, marginal coverage by year, what ACI and TCP recover); the 2025 human-review cross-check
(coverage by review outcome among hand-reviewed sales, descriptive because the review sample is not
random); point-model credibility (section 4.2) including PRB by tier.

## 6. Uncertainty: the bootstrap plan

- **Blocks:** one neighbourhood (`meta_nbhd_code`) in one sale month of a test year. Blocks are
  resampled with replacement within each test year; pooled metrics stratify by year.
- **Replicates:** 2,000 for H1-H4 and 500 for robustness grids; seed from `configs/default.yaml`.
- **Paired across methods:** every method uses the same block draws, so differences get proper
  CIs. **Intervals:** 95% percentile intervals.
- **Implementation:** per block counts of sales and of covered, below and above sales for each
  method and group, then one matrix product of block weights. Coverage, miss rates and mean log
  width get bootstrap CIs this way; medians are point estimates, with a 500-replicate block
  bootstrap where a CI is needed.
- **Cross-check:** naive Clopper-Pearson intervals per group; the README explains why the block
  intervals are wider.
- **Block sensitivity:** H1-H4 repeated with neighbourhood-by-year blocks. Where that CI is more
  than 25% wider than the primary one, the wider CI is reported and both are shown.
- **Scope:** intervals are computed once per origin; the bootstrap resamples test rows only and
  holds fitted models and calibration quantiles fixed, and says so. With five test years, the
  pooled CI does not capture year-to-year variability, so the yearly values are always shown.
- **Multiplicity:** the confirmatory set is the H1-H4 readouts above. No p-values; 95% CIs are not
  adjusted for multiplicity; secondary and robustness readouts are descriptive.

## 7. Robustness checks

| ID | Tier | Check | Rule |
|---|---|---|---|
| R1 | must | Validated vs all test sales, with the flag-type decomposition | = H3 |
| R2 | must | Trend correction on vs off | report the change in pooled and bottom-decile coverage |
| R3 | must | Basic 25-feature model vs full model (same settings) | the full model "closes most of the gap" if its SCP-A gap is less than half the basic model's |
| R4 | must | Nominal 80% and 95% for SCP-A, SCP-B, MCP-dec, TCP and ACI-dec (CQR-B if time allows, as it needs new quantile models) | does the gap persist at other levels |
| R5 | must | Arm A with a row-level random split instead of PIN-grouped | effect of repeat-sale leakage; pairs with H4 |
| R8 | must | Coverage by class group (single-family and townhome vs 211/212), same models | heterogeneity across property types |
| R11 | must | ACS features as joined (look-ahead) added to the point model | if pooled or bottom-decile coverage moves by more than 1 point, say so |
| R12 | must | 2025 scored under the final, human-reviewed flag vs the algorithmic flag | effect of the 2026 validation-regime change |
| R6 | optional | Three calibration seeds for arm A | sensitivity to the split |
| R7 | optional | The 2025-vintage file, test years 2021-2024 | another vintage of features and flags |
| R9 | optional | One-year-lagged IHS index as a feature, keyed on (tract, year) | a legitimate market index |
| R10 | optional | Training window of 4 years vs all prior years | sensitivity to the window |

Optional checks run only after the must-have work is done, in the order R6, R7, R9, R10.

## 8. Fallbacks, decided in advance

- **The strong model and trend correction close most of the gap (R3 rule).** The finding becomes
  "interval honesty depends on the point model", with the basic and full models' gaps side by
  side; H3, H4 and worst-township coverage carry the rest.
- **Static Mondrian fails time-forward** (the most likely case). The finding becomes
  "group-calibrated intervals still under-cover after market shifts; adaptive calibration recovers
  X points for Y% more width". If nothing qualifies, H2 reports the frontier honestly.
- **H3 is small.** Report it by its size relative to the gaps between methods, leading with the
  circular part, group (a).
- **H4 does not replicate.** Report it as a negative result in the robustness table and do not use
  it as a headline.
- **Coverage holds everywhere.** Report a clean validation of conformal AVM intervals across five
  shifting years, with the width each tier needs.

## 9. Reporting rules and deviations

- `scripts/make_report.py` generates every number in README.md and RESULTS.md from
  `results/*.json`; no hand-typed numbers. Coverage in % with one decimal; widths in % of the
  predicted price; every table names the test years, the sample (validated or all) and N.
- Any deviation from this plan is recorded with its date and reason in `docs/decisions.md` and
  listed in RESULTS.md. Results that differ from the plan are reported as measured, with the
  fallback framing above. The repo never claims to be first.

---

## Amendments

The registered rules above are unchanged; wording-only edits are listed in the editorial note at
the end. Each amendment is dated, committed on its own and listed in RESULTS.md with its commit
hash.

### Amendment 1 (2026-12-09, before any model)

Made after a re-check of the first step's work (the data layer) and before any model was fitted: `results/`
held only the data-contract files (`data_2025.json`, `data_2026.json`, `manifest.json`), and no
model, interval or evaluation code existed. It clarifies the plan; no hypothesis, threshold,
method, metric, group or decision rule changes.

1. **The "best tier-aware method"** in the secondary readouts (coverage by township and by income
   quintile, section 5) is the H2 winner. If no method qualifies under H2, it is MCP-dec.

2. **H4 readouts for both groups.** In the bottom predicted-price decile, report coverage, the
   below-interval share and the above-interval share for both groups (test sales whose home has a
   validated sale in the training window, and all other test sales), pooled and by year, under the
   primary definition and the "any earlier filtered sale" definition. The primary contrast (the
   above-interval share of repeat sales minus that of the other sales, for SCP-A) and its decision
   rule are unchanged.

3. **Test-year facts known at registration, in full.** The paragraph "What was known when this was
   written" named only row counts, flag counts and the contract's yearly medians. The files
   committed before registration (`results/data_2026.json` and `results/data_2025.json`, commits
   `cfa44bb` and `be75b9d`, tabulated in DATA.md) also held these facts about sales that include
   the test years 2021-2025:
   - by sale year: rows, the share flagged by `sv_is_outlier` and the median price before the
     filters; filtered sales, validated sales under the algorithmic and the final flag, and the
     algorithmic flagged share after the filters; the test-year totals;
   - pooled over all sale years: price percentiles (minimum, 1st, 50th, 99th, maximum), rows by
     property class and by modeling group, rows carrying each validation reason, the agreement of
     the algorithmic flag with `sv_is_outlier`, multi-card, proration and missing-validation-run
     counts, and townships by triad;
   - the ACS data year of every sale year;
   - the 2025 human review: reviewed rows, their dates and share of 2025 rows, the final review
     labels and the characteristic-change answers before and after the filters, and the
     algorithm-versus-final counts after the filters;
   - the same per-year and pooled counts for the 2025-vintage file (sale years 2016-2024).

   The data work for this amendment added, still before any model: the analyst's answers by
   algorithmic flag for reviewed 2025 sales, a check that the CCAO's final-label rule reproduces
   every reviewed label, and pooled multi-card price and proration counts. None of these facts
   involves a model, a prediction, a residual, an interval or a coverage. The tract-vintage,
   IHS-index and flag-type facts used 2017-2020 sales only.

4. **The interval score,** written out (Gneiting & Raftery 2007). In log
   space at alpha = 0.10, for a sale with log price y and interval [l, u]:

   `IS = (u - l) + (2 / alpha) * (l - y) * 1[y < l] + (2 / alpha) * (y - u) * 1[y > u]`

   averaged over the test sales of a group; lower is better.

5. **Groups for the 2025 human-review cross-check** (registered as "coverage by review outcome").
   The groups come from the analyst's answers in `sv_review_json`, not from the final review label
   in `sv_outlier_reason`: not arm's-length (`is_arms_length` false); flip (`is_flip` true); major
   characteristic change (`has_characteristic_change` = `yes_major`); class change
   (`has_class_change` true); and none of these concerns (arm's-length, no flip, no major
   characteristic or class change). Minor characteristic change (`yes_minor`) is reported too. The
   groups overlap. Each is reported, with N, among the reviewed 2025 test sales the algorithm kept
   (the validated sample) and among those it flagged, with the final label alongside for reference.
   Reason: the final label follows an asymmetric rule (DATA.md section 6). A not-arm's-length or
   flip answer changes it only when the algorithm also flagged the price, so grouping by the final
   label would count algorithm-kept sales the analyst judged not arm's-length as valid. The groups
   are computed by `avmcp.data.analyst_review_groups`.

6. **Salt-independent random splits.** The salted `pin_id` and `doc_id` change with every new
   `.salt`, so a split drawn from them would not reproduce on a fresh clone. The arm-A PIN split,
   its early-stopping subset, the in-window halves of the H1 decomposition, R5's row-level split
   and R6's calibration seeds are therefore drawn with the registered seed from salt-free buckets
   of the raw PIN or document number (`pin_bucket`, `doc_bucket`: 14-bit buckets of SHA-256 over a
   fixed public key, computed at fetch time) through `avmcp.splits`. The splits stay random and
   PIN-grouped as registered. This adds a `splits` section to `configs/default.yaml`; no
   registered value changes. `configs/features.yaml` changed only in the wording of three
   exclusion reasons; every column keeps its classification.

### Amendment 2 (2026-12-09, before any R3 interval or coverage)

Made after a re-check of the point-model and interval steps. `results/` then held the point
metrics of the full and the basic model for 2021-2025 and the first coverage table of the primary
interval methods, all built on the full model. No interval, coverage or other
robustness result of the basic model existed, and no robustness code existed. The amendment
changes how R3 is read; R3's comparison, its rule and the rest of the plan are unchanged.

1. **R3 compares two feature sets, not a weak and a strong model.** R3 (section 7) compares the
   basic 25-feature model with the full 113-feature model under the same LightGBM settings, and
   the first fallback in section 8 reads a full model that "closes most of the gap" as "interval
   honesty depends on the point model". The point metrics show that the full model is barely
   more accurate. Pooled over 2021-2025 on validated sales, its next-year RMSE of log price is
   0.300 against the basic model's 0.304 for arm A, and 0.311 against 0.313 for arm B; the basic
   model has the lower RMSE in 2021 on both arms and in 2024 on arm B (`results/point_metrics.json`,
   `pooled_2021_2025` and `by_year`). So R3 cannot show whether a stronger point model closes the
   gap. It is reported as the sensitivity of the coverage gap to the feature set, next to both
   models' point accuracy. If R3's rule is met, the first fallback reads "the gap depends on which
   inputs the model sees", not on its strength. Wording that presents the full model as the
   stronger one, such as "a basic model left an A-point gap, the full model leaves B", is
   not used.
2. **No retuning.** Every model keeps the frozen LightGBM settings (`configs/frozen.yaml`). A
   variant with stronger regularisation of the categorical inputs, if a later step runs one, is a
   labelled post-hoc check with settings chosen on the 2020 tuning origin only. It is not R3 and
   not part of the confirmatory set.

Correction to Amendment 2's first paragraph (2026-12-09, same day, before any R3 interval or
coverage): "no robustness code existed" was too broad. `scripts/03_intervals.py` already let
`build()` swap prediction columns and defined the column sets that R2 and R3 will pass to it
(`R2_COLUMNS`, `R3_COLUMNS`), and MODEL_CARD.md already showed the basic model's point accuracy
under R3's name (the point metrics named above). No robustness script, run or result beyond
those point metrics existed.

Correction to Amendment 2's item 1 (2026-12-09, same day, before any R3 interval or coverage): it
shortens the quoted wording, which in full reads "a basic model left an A-point gap, and the
full model leaves B points (R3)".

Editorial note (2026-12-19, after all results): wording only. The plan's steps are named by what
they did, the planning-stage pilot and spot check and the later re-checks are described as such,
and references to the planning notes were removed. No hypothesis, threshold, method, metric,
group, decision rule or disclosure changed.
