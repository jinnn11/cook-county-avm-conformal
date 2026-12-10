# Honest price intervals for a home-valuation model

Tier-aware conformal prediction for a Cook County automated valuation model (AVM), tested
time-forward on each sale year from 2021 to 2025.

**Status: in progress.** The data layer, the pre-registration, the point models, the conformal
intervals for 2021-2025 and the evaluation are done: the LightGBM model, its tuning on a separate
2020 origin, its next-year accuracy and its ratio study against IAAO guidance are in
[MODEL_CARD.md](MODEL_CARD.md); the pre-registered readouts H1-H4 with paired block-bootstrap
intervals and the must-have robustness checks are in [RESULTS.md](RESULTS.md), which
`scripts/make_report.py` generates from `results/*.json`. Figures, the demo and this README's
summary of the results come next; this README will report results only from `results/*.json`.
RESULTS.md lists the pre-registration commit and its two amendments: the first made before any
model, the second before any interval or coverage result of robustness check R3.

## The question

A valuation model's 90% price intervals can pass the standard check (about 90% coverage on a
random holdout of past sales) and still be dishonest for some kinds of homes. This project measures
how well split-conformal and tier-aware conformal intervals cover next-year sales in each
predicted-price decile, township and income group, how much of any gap comes from the market moving,
what it costs in interval width to keep every price tier near the target, and how much the
assessor-standard evaluation sample (validated sales only) flatters coverage. The hypotheses,
metrics, decision rules and fallbacks are fixed in [PREREGISTRATION.md](PREREGISTRATION.md),
with dated amendments appended below the registered text.

## Data

The Cook County Assessor's Office publishes the training data of its LightGBM residential model.
This repo reads a version-pinned copy column by column, so the name and address columns are never
requested (only the file footer, which every Parquet reader fetches, passes through memory, and its
statistics are never used or written), replaces parcel and deed numbers with salted hashes, and
never republishes records. Sources, filters with row counts, the data contract and a glossary are
in [DATA.md](DATA.md); prior work is in [docs/prior_work.md](docs/prior_work.md).

## Reproduce

```bash
make setup       # uv sync (Python 3.12), with the MAPIE/crepes cross-check extra
make data        # version check, column-selective fetch, filters, contract tests, DATA.md tables
make tune        # 2020 tuning origin only: 32-configuration LightGBM grid, then ACI gamma and
                 # TCP rho on the 2020 models' predictions -> configs/frozen.yaml
make point       # 2021-2025 point, quantile, sigma-hat and basic models; metrics; MODEL_CARD.md
make intervals   # every interval method for 2021-2025; first coverage table (no CIs)
make evaluate    # coverage by group, the paired block bootstrap, H1-H4 -> results/headline.json
make robust      # R5/R11 models (about 8 minutes), then the must-have robustness checks
make report      # RESULTS.md from results/*.json
make test        # fast tests, as in CI
make fresh-check # CI's steps on a fresh clone of HEAD (no data/), to catch untracked dependencies
```

LightGBM on macOS needs OpenMP (`brew install libomp`). Thread pools are capped at 5.

## Limitations noted so far

The full list comes with the results. Known from the data and interval work:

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
- **The adaptive method learns from a flag set with hindsight.** ACI-dec updates each price tier's
  interval from the misses of validated sales two months earlier. The flag comes from CCAO
  validation runs made after the sales (almost all in July 2026), so the method assumes that the
  same flag would have been known two months after each sale. Scoring all sales with the same
  updates (H3) shows how it covers the sales it did not learn from
  ([docs/decisions.md](docs/decisions.md), item 73).
- **The data may disappear.** The raw file cannot be redistributed; if the CCAO removes or replaces
  it, the version pins detect the change, but the pipeline can no longer be rerun from scratch.

## Attribution and license

Data: Cook County Assessor's Office (CCAO), <https://github.com/ccao-data/model-res-avm>. No
individual sale records are redistributed here; the repo ships code, aggregate metrics and figures
only. Not an official valuation. Code: MIT (see [LICENSE](LICENSE)).
