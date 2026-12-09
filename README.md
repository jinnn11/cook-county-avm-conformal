# Honest price intervals for a home-valuation model

Tier-aware conformal prediction for a Cook County automated valuation model (AVM), tested
time-forward on each sale year from 2021 to 2025.

**Status: in progress.** The data layer and the pre-registration are done; models, intervals and
results come next. No result exists yet, and this README will report results only from
`results/*.json`.

## The question

A valuation model's 90% price intervals can pass the standard check (about 90% coverage on a
random holdout of past sales) and still be dishonest for some kinds of homes. This project measures
how well split-conformal and tier-aware conformal intervals cover next-year sales in each
predicted-price decile, township and income group, how much of any gap comes from the market moving,
what it costs in interval width to keep every price tier near the target, and how much the
assessor-standard evaluation sample (validated sales only) flatters coverage. The hypotheses,
metrics, decision rules and fallbacks are fixed in [PREREGISTRATION.md](PREREGISTRATION.md).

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
make test    # fast tests, as in CI
```

LightGBM on macOS needs OpenMP (`brew install libomp`). Thread pools are capped at 5.

## Attribution and license

Data: Cook County Assessor's Office (CCAO), <https://github.com/ccao-data/model-res-avm>. No
individual sale records are redistributed here; the repo ships code, aggregate metrics and figures
only. Not an official valuation. Code: MIT (see [LICENSE](LICENSE)).
