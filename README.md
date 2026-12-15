# Signal Audit Lab

Tests whether a news or social-media trading signal has a real edge, and keeps a
tamper-evident forward record of predictions.

> **Status: M4 done, M5 groundwork in place.** The engine audits price-only
> signals on real US sector ETF prices, a daily job records their predictions
> before the next open, and the public site at
> https://fyzahm3.github.io/market-sentiment-intelligence/ shows every verdict and
> the live ledger. FinBERT has been evaluated on Financial PhraseBank (an
> in-sample score, since FinBERT was trained on it); Claude has not been run, and
> no text-based signal has been audited on real data (M2 waits on Reddit API
> access). Nothing here is investment advice.

## Why

Backtests are easy to get wrong and hard to check. Signals built from news and
social posts are especially prone to look-ahead: a post gets counted on the day
it was written rather than the day it could have been seen. Signal Audit Lab
gives one answer per signal: leak detected, no edge, inconclusive, or edge
survives. See [docs/PRD.md](docs/PRD.md) for the problem, evidence and
comparison with existing tools.

## What it does today

- **Truncation test.** Recomputes a signal with the future removed and flags
  any past score that changes. Works on any signal as a black box.
- **Fixed backtest convention.** Decide at the close of day T, trade at the
  open of T+1, pay costs on turnover.
- **Honest statistics.** Permutation p-value, deflated Sharpe ratio, and
  results at 0, 10 and 25 bps.
- **Report card.** One verdict with the reasons for it, as Markdown and JSON.
- **Real-price audit.** Audits a price-only signal on daily adjusted prices
  downloaded from yfinance. Price sanity checks run first: non-positive prices
  and suspected unadjusted splits stop the audit; missing ticker-days and long
  calendar gaps are reported.
- **NYSE calendar.** Sessions, holidays, special closures and 13:00 early
  closes come from the NYSE calendar, so "close of T" is the true close.
- **Forward ledger.** Append-only, hash-chained log that rejects predictions
  made after the outcome window opens. `sigaudit ledger record` adds the
  latest session's prediction; `sigaudit ledger score` appends the realised
  return of each finished prediction to a separate hash-chained outcomes file.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
make setup
```

```bash
make check
```

```bash
make demo
```

```bash
make leak-suite
```

`make demo` audits four reference signals on a synthetic market that has a
known planted effect. `make leak-suite` runs the leak check against signals
whose leak status is known in advance and exits non-zero if any is misjudged.

To audit a signal on real prices, run:

```bash
make report-momentum
```

This needs network access. It downloads prices via yfinance into the
gitignored cache `data/cache/`, then writes `reports/momentum_us_sector_etfs.md`
and `.json`. The same audit can be run directly:

```bash
uv run sigaudit audit --signal momentum --universe universes/us_sector_etfs.txt \
  --start 2000-01-01 --end 2026-10-31 --top-k 3 --permutations 500 --seed 0 \
  --n-trials 1 --out reports
```

`--end` is exclusive. Add `--refresh` to re-download the prices instead of
using the cache. The cache is fingerprinted with SHA-256, the fingerprint is
printed on the report card, and a tampered cache fails loudly.

## Live ledger

A scheduled GitHub Actions job (`.github/workflows/ledger.yml`) runs on
weekday evenings after the New York close. It:

1. records the scores of `momentum` and `random` on
   `universes/us_sector_etfs.txt` for the session that just closed, using
   freshly downloaded yfinance prices (top 3, long-only);
2. scores every prediction whose holding period has ended: bought at the open
   of the next session, sold at the open of the session after that, before
   costs and at 10 bps;
3. verifies both files and commits them.

Predictions are in `records/ledger.jsonl` and outcomes in
`records/outcomes.jsonl`; the job creates both on its first run. Each line carries the
hash of the line before it, each outcome names the prediction it scores by
hash, and the git history timestamps every commit. A prediction made after the
next open is refused. On a holiday there is no new session, so nothing is
committed. `random` is there as a control: it should not beat chance.

The job is scheduled several times a night, because GitHub delays scheduled
runs and sometimes drops them; a repeat run finds the session already recorded
and does nothing. A missed session is never back-filled. `sigaudit ledger
verify` reports, for each signal, how many sessions were recorded and which were
missed.

Anyone can check that nothing has been edited, removed or back-dated:

```bash
make setup
uv run sigaudit ledger verify
```

The same steps run locally with `make ledger-record`, `make ledger-score` and
`make ledger-verify` (network access needed for the first two). The record is
too short to say anything yet; no performance figures are quoted here.

## Public site

`sigaudit site build` turns the committed `reports/*.json`, `records/ledger.jsonl`
and `records/outcomes.jsonl` into a static site: a leaderboard of audit verdicts,
one report card page per signal, and a ledger page with hash-chain verification
status and coverage. The raw input files are copied into the site so visitors can
re-check the hashes. The pages use no JavaScript and make no third-party requests.

```bash
make site          # writes _site/
```

`.github/workflows/pages.yml` builds and deploys it to GitHub Pages on pushes to
`main` and after each Ledger run. If hash-chain verification fails, the site is
still built and shows the failure instead of "verified".

## Sentiment models (M5)

The code to score text with a sentiment model, turn the scores into a signal,
check the model's training cutoff against the audit period, and evaluate a
model on a labelled set exists.

- **FinBERT eval:**
  [reports/sentiment/sentiment_eval_finbert.md](reports/sentiment/sentiment_eval_finbert.md),
  produced by `make labelled-phrasebank` then `make eval-sentiment`. FinBERT was
  fine-tuned on Financial PhraseBank, so its score there is in-sample and
  overstates how it does on unseen text; the report says so at the top. It
  measures the pipeline, not real-world accuracy.
- **Claude:** not run (it is billed per call and needs your sign-in).
- **No sentiment signal has been audited** on market data yet: that needs the
  Reddit text from M2.

- Backends: FinBERT (`ProsusAI/finbert`, runs locally, free) and Claude
  (official `anthropic` SDK, billed per call). Their dependencies are an
  optional group, not installed by `make setup`:

  ```bash
  uv sync --group sentiment   # transformers, torch, anthropic
  ```

- A model whose dependencies or credentials are missing is skipped with a
  `SKIPPED` message. Nothing is ever substituted for it.
- Labelled set: not committed (non-commercial licence). `make labelled-phrasebank`
  downloads Financial PhraseBank (Malo et al. 2014, CC BY-NC-SA 3.0) from the
  Hugging Face dataset `takala/financial_phrasebank` and writes the
  all-annotators-agree subset to `data/labelled/financial_phrasebank.csv`
  (`text,label`). `data/labelled/` is gitignored.
- Claude credentials: run `ant auth login` first (browser sign-in, no key), or
  export `ANTHROPIC_API_KEY` in your shell. Never commit a key.
- Cost: the Claude eval prints an estimated cost and stops; nothing is billed
  until you rerun the same command with `--yes`. FinBERT downloads its weights
  on first use.

```bash
make eval-sentiment   # FinBERT eval, then the Claude cost estimate
uv run sigaudit eval-sentiment --labelled data/labelled/financial_phrasebank.csv \
    --model claude --claude-model claude-haiku-5-5 --limit 200 --seed 0 --yes
```

Results go to `reports/sentiment/`. For a signal backed by a model, the report
card carries a model cutoff check: if the audit period starts on or before the
model's training cutoff, the verdict cannot be `EDGE_SURVIVES`.

## Results

The signal is a 20-session momentum score on the nine original Select Sector
SPDR ETFs, holding the top 3 long-only. The parameters were fixed before the
result was seen and were not tuned afterwards. The report covers 2000 to 2026
and includes the data checks, the truncation test, the permutation test and
the cost sensitivity.

<!-- results:start (generated by `make readme`; do not edit by hand) -->
### Audit verdicts

| Signal | Universe | Period | Verdict | Permutation p | Deflated Sharpe | Sharpe at 0 bps | Sharpe at 10 bps | Sharpe at 25 bps | Buy-and-hold Sharpe | Report |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| momentum | us_sector_etfs | 2000-01-03 to 2026-10-30 | `NO_EDGE` | 0.878 | 0.54 | 0.45 | 0.02 | -0.62 | 0.57 | [report](reports/momentum_us_sector_etfs.md) |
| momentum_6m | us_sector_etfs | 2000-01-03 to 2026-10-30 | `NO_EDGE` | 0.257 | 0.93 | 0.58 | 0.38 | 0.09 | 0.57 | [report](reports/momentum_6m_us_sector_etfs.md) |

### Planted-leak suite

| Signal | Kind | Flagged |
| --- | --- | --- |
| `momentum` | honest | no |
| `random` | honest | no |
| `mention_spike` | honest | no |
| `engagement` | honest | no |
| `document_sentiment` | honest | no |
| `leak_future_return` | planted leak | yes |
| `leak_full_sample_zscore` | planted leak | yes |
| `leak_centered_window` | planted leak | yes |
| `leak_backfill` | planted leak | yes |
| `leak_event_time_bucket` | planted leak | yes |
| `leak_archived_engagement` | planted leak | yes |
| `leak_event_date_sentiment` | planted leak | yes |

Planted leaks caught: 7/7. Honest signals wrongly flagged: 0/5.

Live forward ledger, coverage and every report card: https://fyzahm3.github.io/market-sentiment-intelligence/

Generated by `make readme` from `reports/*.json` and the planted-leak suite. Not investment advice.
<!-- results:end -->

## Text data sources (M2)

- **SEC EDGAR 8-K filings** (official, free): `make edgar-8k UNIVERSE=... START=... END=...`
  downloads 8-K and 8-K/A filings for the tickers in a universe file into gitignored
  `data/cache/edgar/`, with an index recording the item codes, the acceptance time (both
  `event_time` and `knowledge_time`) and the first session a filing may be used for. The SEC
  requires a declared name and contact email: export `SEC_USER_AGENT="Your Name you@example.com"`
  first, or the command skips and says so. Requests are limited to 5 per second. Tested on a
  mocked transport only; not yet run against the live site.
- **Arctic Shift Reddit archive:** being added separately. Reddit stopped accepting new Data
  API applications (third-party reports, not confirmed on Reddit's own pages), so the
  official-API collector cannot get credentials.

### How a text signal is audited

`sigaudit audit-text --source edgar|reddit --universe FILE --start ... --end ...`
(`make report-edgar-sentiment`, `make report-reddit-attention`) reads only local data
fetched earlier by `make edgar-8k` or `make arctic-reddit`, and prints `SKIPPED` with the
command to run if it is missing. Each 8-K is split into sentence windows the model can read
whole, scored by FinBERT (scores cached by text hash and model id) and averaged; Reddit
attention is today's log count of distinct authors against its mean over the previous 20
sessions. A document only counts from the first session whose close is at or after the
moment it became known, so a filing accepted at 17:00 New York counts the next day. The
signal then goes through the same truncation test, permutation test and report card as any
other. A universe file should declare `# survivorship: point-in-time` or
`# survivorship: current-constituents`; otherwise the report card says survivorship bias is
not controlled. No text signal has been audited on real data yet.

## Layout

```
src/signal_audit/   library and CLI
tests/              test suite (no network)
docs/               PRD.md (what and why), SPEC.md (how)
universes/          ticker universe files, one per line
reports/            committed report cards (Markdown and JSON)
records/            forward ledger and outcomes, committed by the daily job
data/labels/        small labelled datasets
data/labelled/      labelled sentiment sets you supply (gitignored)
data/cache/         downloaded prices and EDGAR filings (gitignored)
legacy/             the earlier trading-bot version of this project, kept for reference
```

## Roadmap

Done: real prices (M1), the live forward ledger for price-only signals (M3) and
the public site (M4). In progress: sentiment models and their evaluation (M5;
FinBERT evaluated in-sample, Claude not run, no sentiment signal audited yet) and launch (M6; the README results
block is generated, and a pre-registered out-of-sample test of industry
momentum is in [docs/replications/sector_momentum.md](docs/replications/sector_momentum.md)). Waiting: Reddit data (M2), which needs API access.
Milestones and acceptance criteria are in [docs/SPEC.md](docs/SPEC.md).

## Reddit via Arctic Shift

`make arctic-reddit` fetches historical posts from the Arctic Shift community archive
(not Reddit's official API) and writes ticker-level daily aggregates to
`data/aggregates/arctic_shift/`. Raw text stays in gitignored `data/cache/`. Details in
[docs/SPEC.md](docs/SPEC.md).

## Limitations

- Historical Reddit data comes from the Arctic Shift community archive, not Reddit's
  official API: no stated licence, a removal-request form exists, and availability is not
  guaranteed. Only ticker-level aggregates are kept; see the SPEC section "Reddit via Arctic Shift".
- Only one real-price report exists, for a price-only signal. No text-based
  signal has been audited on real data yet.
- The forward ledger covers price-only signals only. A session whose prices are
  not available when the daily job runs is skipped and cannot be added later.
- Long-only, top-k portfolios only.
- The leak check cannot detect a model that memorised the future, or a ticker
  universe chosen with hindsight. The momentum report lists both as checks not
  run. For model-based signals, the model-cutoff check only compares dates with
  the model's published training cutoff; it does not test what the model
  actually remembers.
- The leak check sees engagement (post scores, comment counts) only when it is
  stored as timestamped snapshots. An archive's final value stamped with the
  posting time looks like ordinary data and cannot be detected.
