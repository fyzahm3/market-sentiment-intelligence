.PHONY: setup test lint fmt typecheck check demo leak-suite report-momentum report-momentum-6m \
	ledger-record ledger-score ledger-verify site labelled-phrasebank eval-sentiment readme readme-check integrity report-power report-power-low-turnover edgar-8k arctic-reddit \
	report-edgar-sentiment report-reddit-attention

setup:
	uv sync --all-extras

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

check: lint typecheck test readme-check integrity

demo:
	uv run sigaudit demo

leak-suite:
	uv run sigaudit leak-suite

report-momentum:
	uv run sigaudit audit --signal momentum --universe universes/us_sector_etfs.txt --start 2000-01-01 --end 2026-10-31 --top-k 3 --permutations 500 --seed 0 --n-trials 1 --out reports

# Pre-registered in docs/replications/sector_momentum.md (second momentum trial).
report-momentum-6m:
	uv run sigaudit audit --signal momentum_6m --universe universes/us_sector_etfs.txt --start 2000-01-01 --end 2026-10-31 --top-k 3 --permutations 500 --seed 0 --n-trials 2 --out reports

# Minimum detectable edge on synthetic data (docs/SPEC.md, power study). Slow, so
# not part of `make check`. Writes reports/power/power_study.{json,md}.
report-power:
	uv run sigaudit power-study --seed 0 --runs 30 --permutations 200 --sessions 6748 --sizes 9,30,100 --ics 0,0.005,0.01,0.02,0.03,0.05,0.075,0.1 --out reports/power

# The same grid and seeds with a slower factor, so costs bind less. The design was
# committed before the run (docs/replications/power_low_turnover.md). Slow.
report-power-low-turnover:
	uv run sigaudit power-study --seed 0 --runs 30 --permutations 200 --sessions 6748 --sizes 9,30,100 --ics 0,0.005,0.01,0.02,0.03,0.05,0.075,0.1 --persistence 0.99 --name power_study_low_turnover --out reports/power

# The same commands the daily Ledger workflow runs (.github/workflows/ledger.yml).
# They need network access and write to records/.
ledger-record:
	uv run sigaudit ledger record --signal momentum --universe universes/us_sector_etfs.txt
	uv run sigaudit ledger record --signal momentum_6m --universe universes/us_sector_etfs.txt
	uv run sigaudit ledger record --signal random --universe universes/us_sector_etfs.txt

ledger-score:
	uv run sigaudit ledger score

ledger-verify:
	uv run sigaudit ledger verify

# Regenerate the results block in README.md from reports/*.json and the leak suite.
readme:
	uv run sigaudit readme

readme-check:
	uv run sigaudit readme --check

# Fail if a committed result could have been hand-edited or produced out of order.
integrity:
	uv run sigaudit integrity

site:
	uv run sigaudit site build --out _site

# Sentiment eval on a labelled set you supply (see README). Skips with a message
# if the file or a model's dependencies/credentials are missing. Claude only
# prints its cost estimate here; rerun that command with --yes to pay for it.
LABELLED ?= data/labelled/financial_phrasebank.csv
# Downloads Financial PhraseBank (CC BY-NC-SA 3.0) into gitignored data/labelled/.
labelled-phrasebank:
	uv run sigaudit fetch-phrasebank

eval-sentiment:
	uv run sigaudit eval-sentiment --labelled $(LABELLED) --model finbert
	uv run sigaudit eval-sentiment --labelled $(LABELLED) --model claude

# SEC EDGAR 8-K filings into gitignored data/cache/edgar. Needs network and
# SEC_USER_AGENT ("Your Name you@example.com"); skips with a message without it.
# Not part of `make check`. Example: make edgar-8k UNIVERSE=my_tickers.txt START=2024-01-01 END=2024-12-31
UNIVERSE ?= universes/us_sector_etfs.txt
START ?= 2024-01-01
END ?= 2024-12-31
edgar-8k:
	uv run sigaudit edgar-fetch --universe $(UNIVERSE) --start $(START) --end $(END)

# Historical Reddit via the Arctic Shift community archive (network; not part of check).
# Writes ticker-level aggregates to data/aggregates/arctic_shift/, raw cache to data/cache/.
SUBREDDITS ?= stocks,wallstreetbets,investing
ARCTIC_UNIVERSE ?= universes/us_sector_etfs.txt
ARCTIC_START ?= 2024-01-02
ARCTIC_END ?= 2024-01-09
ARCTIC_MAX_REQUESTS ?= 200
arctic-reddit:
	uv run sigaudit arctic-fetch --subreddits $(SUBREDDITS) --universe $(ARCTIC_UNIVERSE) --start $(ARCTIC_START) --end $(ARCTIC_END) --max-requests $(ARCTIC_MAX_REQUESTS)

# Audit a text signal from the local caches above (no text download; prices via
# yfinance). Each prints SKIPPED and exits 0 if its cache or model is missing.
# Not part of `make check`. Choose a universe with a `# survivorship:` header.
report-edgar-sentiment:
	uv run sigaudit audit-text --source edgar --universe $(UNIVERSE) --start $(START) --end $(END) --top-k 3 --permutations 500 --seed 0 --n-trials 1 --out reports

report-reddit-attention:
	uv run sigaudit audit-text --source reddit --universe $(ARCTIC_UNIVERSE) --start $(ARCTIC_START) --end $(ARCTIC_END) --top-k 3 --permutations 500 --seed 0 --n-trials 1 --out reports
