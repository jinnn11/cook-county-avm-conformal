# Honest price intervals for a home-valuation model

Tier-aware conformal prediction for a Cook County automated valuation model (AVM), tested
time-forward on each sale year from 2021 to 2025.

**Status: in progress.** The data layer, the pre-registration and the point models are done: the
LightGBM model, its tuning on a separate 2020 origin, its next-year accuracy and its ratio study
against IAAO guidance are in [MODEL_CARD.md](MODEL_CARD.md). The conformal intervals are built for
2021-2025, with a first coverage table that has no confidence intervals yet
(`results/coverage_first.json`). The block bootstrap and the pre-registered readouts come next, and
this README will report results only from `results/*.json`. [RESULTS.md](RESULTS.md) lists the pre-registration commit and
its one amendment, made before any model.

## The question

A valuation model's 90% price intervals can pass the standard check (about 90% coverage on a
random holdout of past sales) and still be dishonest for some kinds of homes. This project measures
how well split-conformal and tier-aware conformal intervals cover next-year sales in each
predicted-price decile, township and income group, how much of any gap comes from the market moving,
what it costs in interval width to keep every price tier near the target, and how much the
assessor-standard evaluation sample (validated sales only) flatters coverage. The hypotheses,
metrics, decision rules and fallbacks are fixed in [PREREGISTRATION.md](PREREGISTRATION.md),
with a clarifying amendment appended before any model was fitted.

## Data

The Cook County Assessor's Office publishes the training data of its LightGBM residential model.
This repo reads a version-pinned copy column by column, so the name and address columns are never
requested (only the file footer, which every Parquet reader fetches, passes through memory, and its
statistics are never used or written), replaces parcel and deed numbers with salted hashes, and
never republishes records. Sources, filters with row counts, the data contract and a glossary are
in [DATA.md](DATA.md); prior work is in [docs/prior_work.md](docs/prior_work.md).

## Reproduce

```bash
make setup   # uv sync (Python 3.12)
make data    # version check, column-selective fetch, filters, contract tests, DATA.md tables
make tune    # 2020 tuning origin only: 32-configuration LightGBM grid -> configs/frozen.yaml
make point   # 2021-2025 point, quantile, sigma-hat and basic models; point metrics; MODEL_CARD.md
make test    # fast tests, as in CI
```

LightGBM on macOS needs OpenMP (`brew install libomp`). Thread pools are capped at 5.

## Limitations noted so far

The full list comes with the results. Known from the data work:

- **Mild look-ahead in yearly joined features.** The ACS columns are excluded because they are
  joined by sale year ([DATA.md](DATA.md), section 7), but some kept features are also yearly
  joins whose timing relative to a sale is unknown: the size flags `ind_land_gte_95_percentile`
  and `ind_bldg_gte_95_percentile` compare a home with group thresholds the CCAO computed over an
  unknown window (the thresholds themselves are excluded as redundant), and school ratings and the
  distance to new construction come, like every feature, from the sale year's records (`meta_year`
  equals the sale year on every row). Any of them can carry a little information from after a
  sale.
- **Validation flags define the sample,** and the CCAO's validation regime changed for 2025 sales
  (human review; [DATA.md](DATA.md), section 6). The primary flag is the algorithmic one in every
  year.
- **The data may disappear.** The raw file cannot be redistributed; if the CCAO removes or replaces
  it, the version pins detect the change, but the pipeline can no longer be rerun from scratch.

## Attribution and license

Data: Cook County Assessor's Office (CCAO), <https://github.com/ccao-data/model-res-avm>. No
individual sale records are redistributed here; the repo ships code, aggregate metrics and figures
only. Not an official valuation. Code: MIT (see [LICENSE](LICENSE)).
