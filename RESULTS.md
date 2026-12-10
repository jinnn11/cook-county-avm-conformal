# Results

**Status: in progress.** The point models (Day 2) and the conformal intervals (Day 3) exist; the
pre-registered readouts with confidence intervals come with the evaluation (Day 4). This file will
be filled by `scripts/make_report.py` from `results/*.json`, between generated markers, and every
number in it will come from those files. Until then, the point models are described in
[MODEL_CARD.md](MODEL_CARD.md). The sections below are kept by the generator.

## Pre-registration

- [PREREGISTRATION.md](PREREGISTRATION.md) was registered in commit `e186ad0` on 2026-12-09,
  before any model was fitted and before any evaluation code existed. The settings it cites are
  those of commit `fe0e66a`.
- **Amendment 1** (2026-12-09, before any model), commit `3bffe11`: clarifications after an
  adversarial review of the Day-1 work. It defines the best tier-aware method, has H4 report
  coverage and both miss directions for both groups, lists in full the test-year facts known at
  registration, writes out the interval score, takes the 2025 human-review cross-check groups from
  the analyst's answers instead of the final review label, and draws random splits from salt-free
  keys. See PREREGISTRATION.md, "Amendments", and docs/decisions.md, items 29-39.
- **Amendment 2** (2026-12-09, after the point models and the first coverage table, before any R3
  interval or coverage), commit `1df7281`, with same-day corrections in commits `71cef2f` (what
  existed when it was made) and `3d99da1` (a quotation given in full): robustness check R3 is read
  as a comparison of two feature sets, not of a weak and a strong model, because the full model's
  next-year accuracy is barely above the basic model's (MODEL_CARD.md); R3's comparison and rule are
  unchanged, and no model is retuned. See PREREGISTRATION.md, "Amendments", and docs/decisions.md,
  item 66.

## Deviations from the pre-registration

None so far. Each deviation will be listed here with its date, its reason and its entry in
[docs/decisions.md](docs/decisions.md).
