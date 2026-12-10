# Model card: next-year home-value model for Cook County (research)

A research model, built to test whether conformal price intervals stay honest for every kind of
home. It is not an assessment, an appraisal or an official valuation. Tables between
`BEGIN GENERATED` and `END GENERATED` markers are written by `scripts/make_model_card.py` from
`results/point_metrics.json`, `results/tuning.json` and `results/headline.json` (run by `make point`
and `make report`); the prose around them holds no results.

## Model details

- **Type.** LightGBM gradient-boosted regression trees with squared-error loss on the log of the
  sale price, using LightGBM's native handling of categorical inputs.
- **Inputs.** The 113 whitelisted columns of `configs/features.yaml`: building characteristics,
  location, environment and proximity, parcel shape, assessment geography and sale timing.
  Assessed values, tax bills, owner status, the sale-year price index, the ACS tract data, the
  recent-renovation flag, the condition code and the sale-validation outputs are excluded
  (PREREGISTRATION.md section 1; DATA.md section 2). Every model is checked against the whitelist
  when it is fitted, and `tests/test_features.py` checks every saved model again.
- **Settings.** One LightGBM configuration, chosen on the 2020 tuning origin only (validated
  July-December 2019 sales) and frozen in `configs/frozen.yaml` before any test-year model was fit:

<!-- BEGIN GENERATED: settings -->
| LightGBM setting | Value |
| --- | ---: |
| feature_fraction | 0.7 |
| lambda_l2 | 10 |
| learning_rate | 0.03 |
| min_data_in_leaf | 100 |
| num_leaves | 255 |

Selected from 32 of 32 grid configurations on the 2020 tuning origin (110,850 fitting sales, 22,450 validated July-December 2019 sales scored): RMSE of log price 0.3209 for the selected configuration and 0.3255 for the worst. Early stopping picks the rounds of every later fit; the table under Evaluation lists them.
<!-- END GENERATED: settings -->

- **Rolling origins.** One set of models per test year t = 2021, ..., 2025, fit on validated sales
  of the four previous years:
  - *arm A* fits a random 80% of homes (grouped by parcel, so a home's sales stay together) across
    the whole window and keeps the other 20% for calibration;
  - *arm B* fits through 30 June of t-1 and keeps July-December of t-1 for calibration.

  Early stopping (patience 100 rounds, at most 5,000) picks the number of rounds on a held-out 10%
  of homes (arm A) or on the last three fitting months (arm B); the model is then refit on the
  whole fitting portion with that number of rounds.
- **Time.** Trees cannot extrapolate the sale date, so a forecast sets `time_sale_day` to the last
  day of the fitting window and adds a trend correction: the Theil-Sen slope of the model's own
  monthly time effect over the window's last 24 months, times the months since the window ended.
  Sales inside the window get no correction (DATA.md section 13). As registered, the time effect
  moves only `time_sale_day`; the other calendar inputs, including the `time_sale_post_covid`
  indicator, keep their actual values. A price shift the model attributes to that indicator in
  2020 is therefore not part of the slope for windows that span March 2020 (the 2021 and 2022
  origins). The basic model has no such indicator, so the trend table below compares the two.
- **Companion models,** used by the interval methods, all with the same frozen settings: arm B's
  5% and 95% quantile models (for conformalized quantile regression), shifted by arm B's trend
  correction; sigma-hat, a squared-error regression of out-of-fold absolute residuals from three
  parcel-grouped folds inside arm B's fitting portion, floored at its 1st percentile there; and a
  basic 25-feature model on both arms (robustness check R3).

<!-- BEGIN GENERATED: rounds -->
Boosting rounds chosen by early stopping.

| Test year | Arm A | Arm B | q05 (B) | q95 (B) | sigma-hat (B) | Basic A | Basic B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 218 | 253 | 452 | 204 | 169 | 640 | 253 |
| 2022 | 252 | 338 | 1775 | 176 | 100 | 749 | 489 |
| 2023 | 268 | 253 | 1161 | 287 | 87 | 757 | 538 |
| 2024 | 268 | 199 | 517 | 221 | 121 | 680 | 467 |
| 2025 | 261 | 226 | 973 | 193 | 100 | 581 | 474 |
<!-- END GENERATED: rounds -->

## Intended use

- Research: a realistic point model under which to test conformal prediction intervals by price
  tier, township and income group, time-forward across 2021-2025 (PREREGISTRATION.md).
- Teaching and discussion of valuation-model uncertainty, assessment ratio studies and
  regressivity.

## Out of scope

- Setting, appealing or defending any property's assessed value, a lending decision, or any other
  decision about a real property or a person. The model sees only the assessor's records: it
  misses interior condition, unrecorded renovations and anything a listing or an inspection would
  show.
- Judging the CCAO's own model. The CCAO values every home as of the lien date with all sales up
  to that date; this model forecasts the following year's sales with a frozen time feature, which
  is harder, and it is fit on a filtered sample. No comparable published CCAO performance figure
  was found (docs/prior_work.md, section 4).

## Training data

The CCAO's residential training data for assessment year 2026 (final model run, version-pinned):
single-card, non-prorated sales of property classes with at least 1,000 sales. Training and
calibration use only sales that the CCAO's algorithmic outlier flag keeps (validated sales).
DATA.md documents the sources, filters, row counts and privacy handling. No record leaves the
machine; the repo ships aggregates only.

## Evaluation: next-year forecasts, 2021-2025

Each model forecasts the sales of the year after its window. RMSE, MAE and R-squared are on log
price; MdAPE (median absolute percentage error) and the ratio study are in dollars, with the
predicted value equal to the exponential of the log prediction. The 2020 tuning origin is not
reported.

<!-- BEGIN GENERATED: point_by_year -->
Validated test sales (algorithmic flag 0). A positive median log residual means the model valued homes below their sale prices.

| Test year | Model | N | RMSE (log) | MAE (log) | R² (log) | MdAPE | Median log residual |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | Arm A | 46,579 | 0.299 | 0.218 | 0.814 | 15.2% | 0.088 |
| 2021 | Arm B | 46,579 | 0.325 | 0.241 | 0.780 | 17.3% | 0.134 |
| 2022 | Arm A | 43,460 | 0.289 | 0.206 | 0.826 | 14.1% | 0.028 |
| 2022 | Arm B | 43,460 | 0.294 | 0.207 | 0.821 | 13.9% | -0.011 |
| 2023 | Arm A | 35,444 | 0.311 | 0.222 | 0.807 | 15.0% | 0.026 |
| 2023 | Arm B | 35,444 | 0.329 | 0.232 | 0.784 | 15.7% | -0.071 |
| 2024 | Arm A | 33,957 | 0.305 | 0.223 | 0.810 | 15.7% | 0.076 |
| 2024 | Arm B | 33,957 | 0.305 | 0.224 | 0.811 | 16.1% | 0.083 |
| 2025 | Arm A | 34,798 | 0.299 | 0.214 | 0.823 | 14.6% | 0.047 |
| 2025 | Arm B | 34,798 | 0.298 | 0.213 | 0.824 | 14.5% | 0.041 |
| 2021-2025 | Arm A | 194,238 | 0.300 | 0.216 | 0.818 | 14.9% | 0.054 |
| 2021-2025 | Arm B | 194,238 | 0.311 | 0.224 | 0.805 | 15.6% | 0.039 |
<!-- END GENERATED: point_by_year -->

### Ratio study against IAAO guidance

The IAAO *Standard on Ratio Studies* approved in September 2026 (docs/prior_work.md, section 2)
sets the ranges below for assessments of improved residential property. COD measures uniformity;
PRD, PRB and the new Vertical Equity Indicator (VEI) measure vertical equity. A PRD above its range,
or a PRB or VEI below theirs, means cheaper homes are valued at higher ratios than dearer ones
(regressivity). The statistics are computed on validated test sales with no further outlier
trimming, and `tests/test_ratio_study.py` checks the formulas.

<!-- BEGIN GENERATED: ratio_study -->
| Statistic | IAAO 2026 guidance (improved residential) |
| --- | --- |
| COD | at most 15.0 (general range 5.0-15.0) |
| PRD | 0.98 to 1.03 |
| PRB | -0.05 to 0.05 |
| VEI | -10% to 10%, or an interval overlapping that range |

Validated test sales; ratio = predicted value / sale price. In brackets: whether the statistic meets the guidance.

| Test year | Model | N | Median ratio | COD | PRD | PRB | VEI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | Arm A | 46,579 | 0.915 | 21.6 (**no**) | 1.061 (**no**) | -0.079 (**no**) | -19.7% (**no**) |
| 2021 | Arm B | 46,579 | 0.874 | 21.6 (**no**) | 1.041 (**no**) | -0.041 (yes) | -8.1% (yes) |
| 2022 | Arm A | 43,460 | 0.972 | 22.4 (**no**) | 1.085 (**no**) | -0.114 (**no**) | -34.7% (**no**) |
| 2022 | Arm B | 43,460 | 1.011 | 22.6 (**no**) | 1.084 (**no**) | -0.105 (**no**) | -30.0% (**no**) |
| 2023 | Arm A | 35,444 | 0.975 | 24.6 (**no**) | 1.093 (**no**) | -0.131 (**no**) | -46.1% (**no**) |
| 2023 | Arm B | 35,444 | 1.073 | 24.9 (**no**) | 1.099 (**no**) | -0.137 (**no**) | -46.3% (**no**) |
| 2024 | Arm A | 33,957 | 0.927 | 23.4 (**no**) | 1.080 (**no**) | -0.108 (**no**) | -35.5% (**no**) |
| 2024 | Arm B | 33,957 | 0.920 | 23.6 (**no**) | 1.086 (**no**) | -0.121 (**no**) | -41.0% (**no**) |
| 2025 | Arm A | 34,798 | 0.954 | 23.3 (**no**) | 1.092 (**no**) | -0.124 (**no**) | -43.4% (**no**) |
| 2025 | Arm B | 34,798 | 0.960 | 23.2 (**no**) | 1.093 (**no**) | -0.123 (**no**) | -44.2% (**no**) |
| 2021-2025 | Arm A | 194,238 | 0.948 | 23.1 (**no**) | 1.081 (**no**) | -0.107 (**no**) | -34.1% (**no**) |
| 2021-2025 | Arm B | 194,238 | 0.962 | 24.2 (**no**) | 1.080 (**no**) | -0.094 (**no**) | -28.9% (**no**) |
<!-- END GENERATED: ratio_study -->

<!-- BEGIN GENERATED: ratio_summary -->
- **Arm A:** COD 21.6 to 24.6 across the five test years, above the IAAO ceiling of 15 in 5 of 5 (2021, 2022, 2023, 2024, 2025). Years meeting the guidance: COD 0, PRD 0, PRB 0, VEI 0 of 5.
- **Arm B:** COD 21.6 to 24.9 across the five test years, above the IAAO ceiling of 15 in 5 of 5 (2021, 2022, 2023, 2024, 2025). Years meeting the guidance: COD 0, PRD 0, PRB 1, VEI 1 of 5.
<!-- END GENERATED: ratio_summary -->

These are year-ahead forecasts, not assessments. The IAAO ranges are written for assessments at
the lien date, which can use every sale up to that date. Where COD is above 15 here, the model's
year-ahead values are less uniform than the standard asks of an assessment; that says nothing about
how the CCAO's own assessments perform, and this card does not claim IAAO compliance for any year.

### By predicted-price decile (price tiers)

The price tiers are deciles of the reference prediction, the grouping every interval method uses.
PRB is not shown by tier: inside a band of similar predictions the value proxy varies mostly with
the sale price, so a within-decile PRB is pulled negative by noise in sale prices and says little
about equity (`results/point_metrics.json` keeps it). Grouping by predicted price and grouping by a
proxy built partly from the sale price can point in opposite directions, because both the forecast
and the sale price are noisy; the two sentences under the table compare them.

<!-- BEGIN GENERATED: by_decile -->
Validated test sales of 2021-2025 by predicted-price decile (1 = cheapest; each year's deciles come from arm B's calibration predictions, so test-year deciles are unequal in size).

| Model | Decile | N | Median ratio | COD | MdAPE | Median log residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm B | 1 | 18,615 | 0.859 | 52.2 | 38.2% | 0.152 |
| Arm B | 2 | 18,548 | 0.931 | 41.2 | 28.5% | 0.072 |
| Arm B | 3 | 17,314 | 0.933 | 30.2 | 20.1% | 0.070 |
| Arm B | 4 | 17,686 | 0.954 | 23.5 | 15.4% | 0.047 |
| Arm B | 5 | 18,785 | 0.962 | 19.7 | 13.5% | 0.039 |
| Arm B | 6 | 18,739 | 0.975 | 17.5 | 12.3% | 0.026 |
| Arm B | 7 | 19,969 | 0.982 | 16.4 | 12.0% | 0.018 |
| Arm B | 8 | 21,636 | 0.980 | 16.6 | 12.4% | 0.020 |
| Arm B | 9 | 20,829 | 0.971 | 16.8 | 12.4% | 0.029 |
| Arm B | 10 | 22,117 | 0.969 | 17.7 | 12.9% | 0.032 |
| Arm A | 1 | 18,615 | 0.886 | 50.8 | 37.3% | 0.121 |
| Arm A | 2 | 18,548 | 0.926 | 39.9 | 28.0% | 0.077 |
| Arm A | 3 | 17,314 | 0.927 | 28.7 | 19.3% | 0.076 |
| Arm A | 4 | 17,686 | 0.943 | 22.2 | 14.9% | 0.059 |
| Arm A | 5 | 18,785 | 0.950 | 18.2 | 12.6% | 0.051 |
| Arm A | 6 | 18,739 | 0.955 | 16.3 | 11.6% | 0.046 |
| Arm A | 7 | 19,969 | 0.960 | 15.0 | 11.2% | 0.041 |
| Arm A | 8 | 21,636 | 0.956 | 15.4 | 11.6% | 0.045 |
| Arm A | 9 | 20,829 | 0.951 | 15.7 | 12.0% | 0.051 |
| Arm A | 10 | 22,117 | 0.952 | 17.0 | 12.6% | 0.049 |

The same sales grouped two ways:

- **Arm A:** by predicted price, the cheapest decile's median ratio is 0.886 and the dearest decile's 0.952; by the IAAO value proxy (the VEI's groups), the lowest group's median ratio is 1.242 and the highest group's 0.920.
- **Arm B:** by predicted price, the cheapest decile's median ratio is 0.859 and the dearest decile's 0.969; by the IAAO value proxy (the VEI's groups), the lowest group's median ratio is 1.211 and the highest group's 0.934.
<!-- END GENERATED: by_decile -->

### Trend correction and the basic model (point accuracy only)

<!-- BEGIN GENERATED: r2_r3 -->
Validated test sales, 2021-2025 pooled.

| Model | RMSE (log) | MdAPE | Median log residual | COD | PRD | PRB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm A | 0.300 | 14.9% | 0.054 | 23.1 | 1.081 | -0.107 |
| Arm A, no trend correction (R2) | 0.304 | 15.7% | 0.080 | 23.1 | 1.081 | -0.106 |
| Arm B | 0.311 | 15.6% | 0.039 | 24.2 | 1.080 | -0.094 |
| Arm B, no trend correction (R2) | 0.312 | 16.3% | 0.088 | 23.5 | 1.079 | -0.096 |
| Basic 25-feature model, arm A (R3) | 0.304 | 14.8% | 0.035 | 23.9 | 1.089 | -0.124 |
| Basic 25-feature model, arm B (R3) | 0.313 | 15.5% | 0.004 | 24.7 | 1.085 | -0.105 |
<!-- END GENERATED: r2_r3 -->

The full model has 113 inputs and the basic model 25 (coordinates, sale day, class, township and 20
characteristics of the home and lot; `configs/features.yaml`), with the same frozen settings. The
table below compares their accuracy on next-year sales and on each arm's own calibration sales, and
the last bullet says where the full model's split gain goes. Robustness check R3 reads the
basic-versus-full comparison as one between feature sets, not between a weak and a strong model
(PREREGISTRATION.md, Amendment 2).

<!-- BEGIN GENERATED: full_vs_basic -->
Validated sales. Next-year: test sales of 2021-2025, pooled. Calibration rows: each arm's own calibration sales, pooled over the five origins (arm A: held-out homes inside the fitting window; arm B: July-December of t-1, forecast up to six months ahead).

| Arm | Next-year RMSE, full | basic | Full lower by | Years full is lower | MdAPE, full | basic | Calibration-row RMSE, full | basic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm A | 0.3003 | 0.3036 | 1.1% | 4 of 5 | 14.89% | 14.78% | 0.3001 | 0.3033 |
| Arm B | 0.3106 | 0.3129 | 0.7% | 3 of 5 | 15.61% | 15.54% | 0.2960 | 0.2989 |

- The full model's next-year RMSE is within 1.1% of the basic model's on both arms.
- Pooled over 2021-2025, the full model's next-year RMSE of log price is 1.1% lower than the basic model's for arm A and 0.7% lower for arm B, while its MdAPE is higher on both arms.
- On arm A's calibration homes, which lie inside the fitting window (no forecast), the full model's RMSE is 0.6% to 1.3% lower than the basic model's across the five origins; on arm B's calibration half-year it is between 0.1% higher and 2.3% lower.
- In the ten full models of 2021-2025 (both arms), categorical inputs carry 71% to 76% of the split gain; the input with the most gain is `loc_school_secondary_district_geoid` in 10 of 10 models (38% to 42% of the gain).
<!-- END GENERATED: full_vs_basic -->

<!-- BEGIN GENERATED: trend -->
Trends in log points per year (x 100; about % per year): 12 x the Theil-Sen slope of the monthly medians over the last 24 months of each fitting window.

| Test year | Model | Fitting window ends | Quality-adjusted trend | Raw median trend |
| --- | --- | ---: | ---: | ---: |
| 2021 | Arm A | 2020-12-31 | 4.3 | 9.7 |
| 2021 | Arm B | 2020-06-30 | 1.8 | 5.6 |
| 2021 | Basic, arm A | 2020-12-31 | 7.7 | 9.7 |
| 2021 | Basic, arm B | 2020-06-30 | 2.8 | 5.6 |
| 2022 | Arm A | 2021-12-31 | 9.2 | 10.9 |
| 2022 | Arm B | 2021-06-30 | 7.9 | 14.3 |
| 2022 | Basic, arm A | 2021-12-31 | 11.5 | 10.9 |
| 2022 | Basic, arm B | 2021-06-30 | 10.7 | 14.3 |
| 2023 | Arm A | 2022-12-31 | 5.8 | 1.2 |
| 2023 | Arm B | 2022-06-30 | 9.8 | 7.5 |
| 2023 | Basic, arm A | 2022-12-31 | 6.0 | 1.2 |
| 2023 | Basic, arm B | 2022-06-30 | 10.5 | 7.5 |
| 2024 | Arm A | 2023-12-31 | 2.0 | 0.1 |
| 2024 | Arm B | 2023-06-30 | 2.1 | 1.3 |
| 2024 | Basic, arm A | 2023-12-31 | 2.3 | 0.1 |
| 2024 | Basic, arm B | 2023-06-30 | 2.5 | 1.3 |
| 2025 | Arm A | 2024-12-31 | 3.7 | 7.6 |
| 2025 | Arm B | 2024-06-30 | 3.5 | 6.6 |
| 2025 | Basic, arm A | 2024-12-31 | 6.7 | 7.6 |
| 2025 | Basic, arm B | 2024-06-30 | 5.9 | 6.6 |
<!-- END GENERATED: trend -->

## Interval results

The conformal layer and its evaluation are the project's main subject; RESULTS.md has every
readout by year with its results keys, and the README the headline tables.

<!-- BEGIN GENERATED: intervals -->
Nominal 90% conformal intervals around this model's predictions (arm A or arm B, by method). Validated test sales pooled 2021-2025 (N = 194,238); brackets hold the 95% block-bootstrap intervals of RESULTS.md († where the neighbourhood x test-year interval is reported). Median width is (exp(upper) - exp(lower)) / exp(prediction).

| Method | Coverage | Cheapest decile | Worst decile-year | Median width |
| --- | --- | --- | --- | --- |
| SCP-A | 90.1% [89.3, 90.8]† | 60.7% [58.7, 62.7]† | 55.6% [51.6, 57.7]† (decile 1, 2024) | 100.6% |
| SCP-B | 88.9% [88.1, 89.6]† | 57.8% [56.2, 59.7]† | 53.0% [51.1, 55.2]† (decile 1, 2021) | 100.0% |
| CQR-B | 87.3% [87.0, 87.5]† | 88.5% [87.6, 89.3]† | 78.4% [76.5, 80.4]† (decile 2, 2021) | 72.7% |
| MCP-dec | 88.0% [87.5, 88.5]† | 88.6% [87.3, 89.9]† | 82.7% [80.2, 84.0]† (decile 5, 2023) | 68.9% |
| ACI-dec | 88.4% [88.0, 88.9]† | 88.9% [87.7, 90.2]† | 84.3% [81.9, 85.4]† (decile 5, 2023) | 71.0% |
| TCP | 89.9% [89.1, 90.7]† | 60.1% [58.2, 62.2]† | 56.0% [51.7, 57.9]† (decile 1, 2024) | 99.2% |
| NCP-B | 87.6% [87.3, 87.9]† | 90.7% [89.9, 91.5]† | 81.8% [79.8, 82.4]† (decile 7, 2021) | 69.7% |
| MCQR-dec | 87.4% [87.2, 87.7]† | 88.7% [87.8, 89.5]† | 80.5% [78.6, 81.5]† (decile 4, 2021) | 72.7% |

- **H1 supported:** SCP-A covers 60.7% [58.7, 62.7]† of the cheapest predicted-price decile and 96.6% [96.3, 96.9]† of the most expensive, a gap of +35.9 [+33.9, +37.9]† points.
- **H2, no method qualifies:** no method keeps every decile at 88.0% or more in every test year.
- **H3 detectable:** adding the flagged sales changes SCP-A's cheapest-decile coverage by -4.2 [-4.6, -3.9]† points.
- **H4 replicates:** in the cheapest decile, repeat sales land above SCP-A's interval +33.3 [+30.9, +35.7]† points more often than other sales; the model partly anchors to a home's earlier sale price: most of the repeat-sale effect remains where the model never saw that price.
<!-- END GENERATED: intervals -->

## Limitations

- **Sold homes are not a random sample of homes,** so every metric here describes homes that sold.
- **Stale characteristics.** The assessor's records can miss renovations and other changes; the
  2025 human review found sales with a major characteristic change (DATA.md section 6).
- **Mild look-ahead in yearly joined features.** Every feature comes from the sale year's records.
  The ACS tract data are excluded for that reason, but school ratings, the distance to new
  construction and the CCAO's size flags are also yearly joins whose timing relative to a sale is
  unknown (README, limitations).
- **The sample is defined by sale validation,** whose flag depends on the sale price, and the CCAO's
  validation regime changed for 2025 sales. Training uses the same algorithmic flag in every year.
- **Five test years** are few market regimes, and the forecasts assume the last 24 months' trend
  continues for up to 18 months.
- **The extra features add little accuracy.** The 113-feature model is barely more accurate than
  the 25-feature basic model, next year and on its own calibration sales, and most of its split
  gain goes to its categorical inputs, led by a school-district code (section "Trend correction and
  the basic model").

## Ethical considerations

<!-- BEGIN GENERATED: ethics -->
- Valuation errors in property tax fall hardest on owners of cheaper homes when those homes are over-valued. The decile table and the PRB and VEI above show this model's direction. Whether its intervals are honest for cheap homes is the project's main question: its standard split-conformal intervals cover 60.7% [58.7, 62.7]† of the cheapest predicted-price decile against a nominal 90%, so read at face value they overstate certainty most for cheap homes (section "Interval results").
<!-- END GENERATED: ethics -->
- Privacy: names and addresses are never read, parcel and deed numbers exist only as salted hashes,
  and no row-level output leaves `data/` (DATA.md section 2).
