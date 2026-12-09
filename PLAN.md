# Build log

One line per finished step (newest last). Numbers come from `results/`.

- 2026-12-09 Step 1 (data): scaffold (uv, Makefile, CI, ruff, configs); `scripts/01_fetch.py` with version pins, column-selective read, salted ID hashing, algorithmic flag and filters; contract, flag, feature, privacy and fetch tests; DATA.md with every filter's row counts; docs/prior_work.md (novelty search, IAAO 2026 edition, AVM rule); PREREGISTRATION.md committed alone in e186ad0. `make data` passes: 2026 file 405,195 rows -> 397,184 filtered sales, 372,779 validated (results/data_2026.json).
