# Cook County AVM conformal intervals. Every target runs inside the locked uv environment.
# Thread caps keep the pipeline at 5 cores (configs/default.yaml: threads).

UV      ?= uv
PY      := $(UV) run python
PYTEST  := $(UV) run pytest
ROBUST  ?= must

export OMP_NUM_THREADS=5
export MKL_NUM_THREADS=5
export OPENBLAS_NUM_THREADS=5
export VECLIB_MAXIMUM_THREADS=5
export NUMEXPR_NUM_THREADS=5
export LOKY_MAX_CPU_COUNT=5

.PHONY: setup data tune point intervals evaluate robust figures demo report all test fresh-check lint format clean-interim

setup:            ## install the locked environment, with the MAPIE/crepes cross-check extra used by the tests
	$(UV) sync --extra crosscheck

data:             ## version check, column-selective fetch (2026 + 2025), filters, contract tests, DATA.md tables
	$(PY) scripts/01_fetch.py --year 2026
	$(PY) scripts/01_fetch.py --year 2025
	$(PYTEST) -q -m slow tests/test_contract.py tests/test_flags.py
	$(PYTEST) -q tests/test_privacy.py tests/test_features.py
	$(PY) scripts/make_data_md.py

tune:             ## 2020 tuning origin only: LightGBM grid, 2020 arm A/B models, ACI gamma, TCP rho -> configs/frozen.yaml
	$(PY) scripts/02_point_models.py --tune
	$(PY) scripts/03_intervals.py --tune

point:            ## 2021-2025: arms A/B, CQR quantile, sigma-hat and basic models; point metrics; MODEL_CARD.md
	$(PY) scripts/02_point_models.py
	$(PY) scripts/02_point_models.py --metrics
	$(PY) scripts/make_model_card.py
	$(PY) scripts/make_data_md.py

intervals:        ## every interval method per origin; first coverage table (no CIs)
	$(PY) scripts/03_intervals.py

evaluate:         ## coverage by group, the paired block bootstrap and H1-H4 -> results/headline.json etc.
	$(PY) scripts/04_evaluate.py

robust:           ## R5/R11 models (loaded when cached), then the must-have checks -> results/robustness/; ROBUST=all adds R6, R9, R10
	$(PY) scripts/05_robustness.py --fit --tier $(ROBUST)
	$(PY) scripts/05_robustness.py --tier $(ROBUST)

figures:          ## Figure 1 and the result plots from results/*.json (needs pdflatex and pdftoppm); the demo's link preview
	$(PY) scripts/06_figures.py
	cp figures/overview_thumbnail.png docs/og.png

demo:             ## docs/data for the static demo: aggregates and synthetic profiles (needs data/)
	$(PY) scripts/07_export_demo.py

report:           ## RESULTS.md, README.md, MODEL_CARD.md and DATA.md tables from results/*.json
	$(PY) scripts/make_report.py
	$(PY) scripts/make_model_card.py
	$(PY) scripts/make_data_md.py

all: ROBUST = all
all: data tune point intervals evaluate robust figures demo report    ## every step, with the optional robustness checks

test:             ## fast tests (no data needed), as in CI
	$(PYTEST) -q -m "not slow"

fresh-check:      ## CI's steps on a fresh clone of HEAD in a temporary directory (no data/, no caches)
	@tmp=$$(mktemp -d) && git clone -q . "$$tmp/repo" && cd "$$tmp/repo" && \
	  $(UV) sync --frozen --extra crosscheck -q && $(UV) run ruff check . && $(UV) run ruff format --check . && \
	  $(UV) run pytest -q -m "not slow"; status=$$?; rm -rf "$$tmp"; exit $$status

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

clean-interim:    ## remove fetched interim tables (re-run `make data` to rebuild)
	rm -f data/interim/sales_*.parquet
