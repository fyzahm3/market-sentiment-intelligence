# Signal Audit Lab — Build Spec

Technical companion to [PRD.md](PRD.md). The PRD says what and why; this says how.

## 1. Architecture

```mermaid
graph LR
    A[Adapters: prices, Reddit, news, EDGAR] --> B[Point-in-time store]
    B --> C[MarketData]
    C --> D[Signal.compute]
    D --> E[Audit runner]
    E --> E1[Truncation test]
    E --> E2[Backtest + costs]
    E --> E3[Baselines + permutation test]
    E --> E4[Deflated Sharpe]
    E1 & E2 & E3 & E4 --> F[Report card: verdict]
    D --> G[Forward ledger: hash-chained JSONL]
    F --> H[Static site]
    G --> H
```

Everything runs as a library plus a CLI. There is no server in v1: scheduled
GitHub Actions jobs run the pipeline and commit outputs, and a static site
reads them. This keeps hosting at $0.

## 2. Repository layout

```
src/signal_audit/
  config.py            settings from environment
  sessions.py          NYSE calendar: sessions, holidays, early closes
  data/
    pit.py             PointInTimeStore
    market.py          MarketData (prices + documents + engagement) and truncate()
    synthetic.py       seeded synthetic data for demos and tests
    adapters/
      prices.py        yfinance loader
      reddit.py        official Reddit API client
    sanity.py          price sanity checks run before real-data audits
    universe.py        universe file parser
  signals/
    base.py            Signal protocol
    examples.py        honest reference signals
    planted.py         deliberately leaky signals for the leak suite
  audit/
    backtest.py        close-T decision, open-T+1 execution, costs, rank IC
    metrics.py         Sharpe, drawdown, PSR, deflated Sharpe
    baselines.py       buy-and-hold, permutation test
    leakage.py         truncation test
    report.py          AuditReport and verdict
    runner.py          audit_signal(), leak suite
    power.py           power study: detection rate by planted edge and universe size
  ledger/
    ledger.py          append-only hash-chained ledger
    outcomes.py        realised outcomes, in their own hash chain
  cli.py               sigaudit entry point
tests/                 one test module per source module
docs/                  PRD.md, SPEC.md
data/labels/           small labelled sets (tracked)
data/cache/            downloaded data (ignored)
universes/             ticker universe files (tracked)
reports/               committed report cards (Markdown and JSON)
records/               forward ledger and outcomes, committed by the daily job
legacy/                the previous trading-bot project, frozen
```

## 3. Core concepts

### 3.1 Two timestamps on every record
- `event_time`: when the thing happened (post created, article published).
- `knowledge_time`: when this system could first have known it.

For live collection, `knowledge_time` is the fetch time. For archives it is
`event_time` plus a declared lag, and any result built on archives states that
assumption. `knowledge_time >= event_time` is enforced. Both are tz-aware UTC.

All "as of" queries filter on `knowledge_time`. Filtering on `event_time` is the
most common real-world leak and is one of the planted leaks.

### 3.2 Decision and execution convention
- A score for date T may use anything known by the **close of T**
  (16:00 America/New_York).
- Orders execute at the **open of T+1**.
- The position earns the open-to-open return from T+1 to T+2.
- Costs are `turnover × bps / 10_000`, charged when weights change.

This is fixed in `audit/backtest.py`. Signals never choose their own fill price.

Sessions, holidays (with their weekend-observance rules), special closures and
13:00 early closes come from the NYSE (`XNYS`) calendar of the free
`exchange_calendars` package, wrapped in `sessions.py`. "Close of T" is the
true close, so a document seen at 14:00 New York on the day after Thanksgiving
counts toward the next session. Synthetic data uses every weekday; a weekday
that is not an NYSE session keeps regular 09:30 and 16:00 times.

### 3.3 Signal interface

```python
class Signal(Protocol):
    name: str

    def compute(self, data: MarketData) -> pd.DataFrame: ...
```

`compute` returns a frame indexed by date with one column per ticker. Higher
score means more bullish; NaN means no opinion. An honest signal's row for date
T depends only on data known by the close of T.

### 3.4 Truncation test (the core leak check)
1. Compute scores on the full dataset → `S_full`.
2. Pick cut dates. For each cut `c`, build `data.truncate(c)` (prices up to `c`,
   documents and engagement snapshots with `knowledge_time` ≤ close of `c`) and
   compute → `S_c`.
3. Compare `S_full` and `S_c` on all dates ≤ `c`. Any difference beyond
   tolerance is a leak: the past changed when the future was removed.

This catches full-sample normalisation, centred windows, negative shifts,
back-filling, event-time bucketing and archived engagement. Engagement leaks
(a post's score or comment count read at a later value than was visible at the
decision) are caught only when engagement is stored as snapshots, each with its
own `knowledge_time`. It does **not** catch a model that memorised the future
(handled by the model-cutoff check, P1) or a universe chosen with hindsight
(survivorship, P2). The report card lists which checks ran.

### 3.5 Statistics
- **Permutation test:** shuffle the date order of the score matrix, re-run the
  backtest, repeat N times. p-value = (1 + count(null Sharpe ≥ observed)) / (N + 1).
- **Deflated Sharpe ratio** (Bailey & López de Prado, 2014): probability the
  true Sharpe exceeds zero given sample length, skew, kurtosis and the number of
  variants tried. `n_trials` must be reported honestly by the user; the report
  card prints it.
- **Cost sensitivity:** Sharpe at 0, 10 and 25 bps.

### 3.6 Verdict rules

| Verdict | Rule |
|---|---|
| `LEAK_DETECTED` | Truncation test failed. Performance numbers are void. |
| `EDGE_SURVIVES` | No leak, permutation p ≤ 0.05, deflated Sharpe ≥ 0.95, and Sharpe at 25 bps > 0 |
| `NO_EDGE` | No leak, and permutation p > 0.20 or Sharpe at 10 bps ≤ 0 |
| `INCONCLUSIVE` | Anything else |

Thresholds live in one place (`audit/report.py`) and are printed on every report.

### 3.7 Forward ledger
- JSONL, one entry per line: `seq`, `made_at`, `signal`, `as_of`, `scores`,
  `universe`, `top_k`, `prev_hash`, `hash`.
- `hash` = SHA-256 of the canonical JSON of the entry without `hash`.
  `universe` and `top_k` were added later and are hashed only when set, so an
  entry in the original format keeps its hash.
- `as_of` must be an NYSE session. An entry is on time only if `made_at` is
  before the open of the session after `as_of`. Late entries are rejected.
- `sigaudit ledger record` uses the latest completed session as `as_of`. It is
  idempotent per (signal, universe, `as_of`), and records nothing if the
  price data does not yet contain that session.
- `sigaudit ledger wait-for-close` sleeps until 45 minutes after today's
  close when that is at most 330 minutes away, otherwise returns at once. The
  scheduled job runs it first, so afternoon triggers that GitHub starts before
  the close still record that evening's session.
- The file is committed to git by the scheduled job, so commit history is an
  independent timestamp.
- Outcomes are written to a separate file; predictions are never edited.
  `sigaudit ledger score` appends one outcome per entry once its holding
  period is over: bought at the open of the session after `as_of`, sold at the
  next session's open. Each outcome stores `seq`, `made_at`, `entry_seq`,
  `entry_hash`, `signal`, `universe`, `as_of`, `top_k`, `entered`,
  `exited`, `weights`, `ticker_returns`, `gross_return`, `turnover`,
  `cost_bps` (10), `net_return`, `price_source`, `prev_hash` and `hash`.
  Returns come from `audit/backtest.py`; turnover is measured from the previous
  session's ledger weights for the same signal, as in the backtest.
- `sigaudit ledger verify` checks both chains, that every outcome names an
  existing entry by `seq` and `hash`, that no entry is scored twice, and that
  no outcome was written before its holding period ended. It also prints, per
  (signal, universe), the NYSE sessions recorded and missed since the first
  entry (`ledger/coverage.py`); this is informational and never changes the
  exit code.

### 3.8 Power study (`make report-power`)
How large an honest edge must be before the audit reports `EDGE_SURVIVES`, so
a `NO_EDGE` verdict can be read as evidence of no edge or as a test too weak
to see one.

- Market (`data/synthetic.py`, `factor_market`): daily open-to-open return
  `r[t,i] = beta_i·m[t] + e[t,i] + edge·x[t-1,i]` with a common market factor,
  Gaussian idiosyncratic noise and a per-ticker AR(1) factor `x`. The close of
  t reveals `x[t]` (`close = open·exp(reveal_scale·x)`). Defaults and the
  reasons for them are in `FactorMarketParams`.
- Signal (`signals/examples.py`, `OpenToCloseSignal`): `log(close/open)` of
  session T. It reads only prices known at the close of T and passes the
  truncation test; the position it drives earns `r[T+1]`, which carries the
  edge, under the fixed execution convention.
- Strength is the planted IC: `edge = idio_vol·IC/sqrt(1-IC²)`. Each cell also
  reports the realised IC, the mean daily cross-sectional Spearman correlation
  between the score at T and the open-to-open return from T+1 to T+2
  (`audit/backtest.py`, `rank_ic`).
- Study (`audit/power.py`, pure): for every universe size and planted IC, the
  full `audit_signal` pipeline runs on `runs` seeded markets with the session
  count of the real audits, top third of the universe held, the usual costs and
  thresholds. Per cell: verdict counts, detection rate (`EDGE_SURVIVES`) with a
  Wilson 95% interval, runs passing the permutation test alone, mean realised
  IC and mean Sharpe per cost level. The minimum detectable edge is the
  smallest planted IC in the grid detected in at least 80% of runs. Run seeds
  derive from (seed, universe size, run), so all strengths share one market
  path per run.
- `sigaudit power-study` writes `reports/power/power_study.json` and the
  markdown rendered from it. Every sentence in the markdown that depends on a
  result is generated from the numbers. Not part of `make check` (slow).
- Low-turnover variant (`make report-power-low-turnover`): the same grid, seeds
  and run counts with factor persistence 0.99 instead of 0.95, so the score
  turns over less and the cost gates bind less. Both studies draw the same
  shocks, so they compare run for run. The design was fixed before the run in
  `docs/replications/power_low_turnover.md`. When a study's market differs from
  the default, its markdown lists the differences and the resulting turnover.
- `sigaudit integrity` re-renders the markdown, recomputes each run's verdict
  from its stored statistics, and recomputes every count, rate, interval, mean
  and the minimum detectable edge from the stored per-run results.

## 4. Milestone acceptance criteria

### M0 — Scaffold (done)
- `make check` passes: lint, types, tests.
- `sigaudit demo` prints report cards for an honest, a random and a leaky signal.
- `sigaudit leak-suite` flags every planted leak and no honest signal.
- CI workflow present.

### M1 — Real prices (done; target: `make report-momentum`)
- `sigaudit audit --signal momentum --universe <file> --start --end` on real data.
- Price sanity checks: no negative prices, gaps reported, split adjustment confirmed.
- Report card for momentum committed under `reports/`, generated by a `make` target.

### M2 — Text data (SEC EDGAR 8-K filings; Reddit archive)
- Text sources: SEC EDGAR 8-K filings (official; `sigaudit edgar-fetch`, `make edgar-8k`)
  and the Arctic Shift Reddit archive (being added separately). Reddit stopped accepting
  new Data API applications (third-party reports, not confirmed on Reddit's own pages),
  so the official Reddit client below has no credentials to run with.
- EDGAR: `knowledge_time` is the filing's acceptance time; a filing accepted after the
  close of T counts for T+1. Declared `SEC_USER_AGENT` required, at most 5 requests per
  second. Cached under gitignored `data/cache/edgar/`; nothing from EDGAR is committed.
  Field names in the submissions JSON come from the SEC's published schema and still need
  a live check.
- Collector job writes ticker-tagged posts with both timestamps.
- Mention-spike signal audited; report card committed.
- Ticker extraction evaluated on a labelled sample (precision and recall reported).

### Reddit via Arctic Shift (M2 data source)
Reddit's official Data API is not an option for new projects (third-party reports say it
stopped accepting new applications), so historical posts come from
[Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift), a community archive. It is
not Reddit's official API, it states no licence, it has a removal-request form, and its
availability is not guaranteed. `sigaudit arctic-fetch` (`make arctic-reddit`) makes at most
one request per second, honours its 429 reset headers, and stops at `--max-requests`.
Failed requests and unfetched windows are counted and reported, never swallowed.
A post's `knowledge_time` is its `created_utc`; its score and comment count are only known
from `retrieved_on`, so they are never read as of creation. Each post is assigned to the first
NYSE session whose close is at or after `knowledge_time` (`decision_session`). Raw text is
cached only in gitignored `data/cache/arctic_shift/`; only ticker-level daily aggregates
(posts and distinct hashed authors per session and ticker) are written to
`data/aggregates/arctic_shift/`, with no text, ids or author names.

### From text sources to an audit (`sigaudit audit-text`)
- `signals/text.py` (pure): `daily_text_scores(documents, dates, tickers, value_column,
  carry_sessions=0, halflife=1, min_docs=1)` turns documents with a value into a score
  frame. A document counts from its decision session (first session whose close is at or
  after `knowledge_time`) onward; per (session, ticker) the score is the mean value, or with
  `carry_sessions` > 0 a weighted mean over that many earlier sessions with weight
  `0.5 ** (age / halflife)`. Only earlier rows feed later ones. `DocumentSentimentSignal`
  (honest, in the leak suite) reads a precomputed `sentiment` column; the planted leak
  `EventDateSentimentSignal` (`leak_event_date_sentiment`) puts each document on the New
  York calendar date of its `event_time` instead, so an 8-K accepted at 17:00 counts that
  day. The synthetic market's documents carry a `sentiment` drawn from its own generator.
- `EdgarSentimentSignal` (`signals/sentiment.py`) is `SentimentSignal` with the model wrapped
  in `sentiment/chunking.ChunkedModel`: `chunk_text` packs whole sentences into windows of
  at most 300 words (a longer sentence is cut into word windows), each window is scored and
  the document score is the mean; any failed window fails the document. Training-cutoff guard
  and model-cutoff check are `SentimentSignal`'s. `sentiment/cache.DiskCachedModel` keeps
  scores in `data/cache/sentiment_scores/<model id>.jsonl`, keyed by text SHA-256 and model
  id; failures are not cached. `data/adapters/edgar.load_edgar_documents` reads the cached
  index and texts, checks each text against its SHA-256 and lists filings without text.
- `RedditAttentionSignal` (`signals/attention.py`): `log(1 + n_unique_authors)` minus its
  mean over the previous `window` (20) sessions, NaN without a full known history.
  `arctic_shift.merge_aggregates` keeps only sessions whose whole decision window lies inside
  a file's fetch range (edge sessions are partial), fills uncovered tickers with zero, drops
  identical overlaps and raises on conflicting counts for the same (session, ticker,
  subreddit set); different subreddit sets are never combined. Each merged row is a record
  known at its session's close.
- Universe files may declare `# survivorship: point-in-time` or
  `# survivorship: current-constituents` (`data/universe.py`); without it the universe is
  `unknown`. For `current-constituents` and `unknown` the report card's checks not run say
  that survivorship bias is not controlled; `point-in-time` is reported as declared, not
  verified.
- `sigaudit audit-text --source edgar|reddit --universe FILE --start --end [audit options]`
  (`make report-edgar-sentiment`, `make report-reddit-attention`) builds the signal from local
  data only and runs the normal audit. Missing cache, aggregates or model: prints `SKIPPED`
  with the command to run first, exits 0.
- Tested end to end on `synthetic_text_market` (documents with a tone in their text, some
  published after the close or seen days late) with a fixture model: informative documents
  give EDGE_SURVIVES, noise documents NO_EDGE. No text signal has been audited on real data.

### M3 — Forward ledger live (done for price-only signals; targets: `make ledger-record`, `make ledger-score`, `make ledger-verify`)
- `sigaudit ledger record` and `sigaudit ledger score` commands.
- Scheduled workflow (`.github/workflows/ledger.yml`) commits one entry per
  trading day per signal (`momentum` and `random` on the sector ETFs) to
  `records/`.
- Trading-holiday calendar in place (NYSE calendar, including early closes).

### M4 — Public site
- Static site built from `reports/` and the ledger; deployed on a free host.
- Shows leaderboard, per-signal report card, and ledger with verification status.
- `sigaudit site build --out _site [--reports DIR] [--records DIR] [--source-commit SHA]
  [--repo-url URL] [--now ISO]`. `site/render.py` is pure (loaded data in, file
  contents out); `site/build.py` does the I/O.
- Inputs are `reports/*.json`, `records/ledger.jsonl`, `records/outcomes.jsonl` only.
  Numbers are formatted, never recomputed, except counts and the compounded and mean
  net return of scored outcomes per (signal, universe). Raw inputs are copied to
  `_site/data/`.
- Pages: `index.html` (leaderboard, forward-ledger summary, verification status),
  `reports/<stem>.html` per report, `ledger.html` (coverage with missed dates, every
  entry and outcome, how to re-verify).
- A verification failure is shown on the site and printed as a warning; exit code is 0.
  Missing files give a "none yet" state; malformed JSON raises.
- The build writes a `.sigaudit-site` marker and only deletes an existing `--out`
  directory that is empty or carries that marker; anything else is refused.
- Output is deterministic for the same inputs, `--now` and commit. No JavaScript, no
  external requests; light and dark colour schemes.
- Deployed by `.github/workflows/pages.yml` (push to `main`, after the Ledger workflow
  completes, manual dispatch) with the official GitHub Pages actions.

### M5 — Sentiment signals (groundwork built; no model evaluated yet; target: `make eval-sentiment`)
- FinBERT signal; LLM signal behind a pluggable backend.
- Eval harness: accuracy, macro-F1, latency, cost per 1k documents, with real
  API calls only. A missing key skips the model; it never falls back to a mock.
- Model-cutoff check wired into the report card.

Implementation:
- `sentiment/base.py`: `SentimentModel` protocol (`name`, `model_id`,
  `training_cutoff`, `cutoff_source`, `cost_usd`, `estimate_cost_usd(texts)`,
  `predict(texts)`). `predict` returns a `Prediction(label, score)` with score in
  [-1, 1], or a `PredictionFailure(reason)` for a refusal or unparseable output,
  so failures are counted, never dropped. A missing dependency or credential
  raises `ModelUnavailable(reason)`.
- Backends import their dependencies in the constructor. They come from the
  `sentiment` dependency group (`uv sync --group sentiment`), which
  `uv sync --all-extras` (CI, ledger job) does not install.
  - `sentiment/finbert.py`: `ProsusAI/finbert` through a `transformers`
    pipeline, eval mode, all class probabilities; score = P(positive) -
    P(negative); cost 0. Training cutoff 2019-12-31 is an assumed upper bound,
    recorded with its reasoning in `CUTOFF_SOURCES`; verify before relying on it.
  - `sentiment/claude.py`: official `anthropic` SDK, zero-argument client
    (credentials from `ant auth login` or `ANTHROPIC_API_KEY`), one
    `messages.create` call per document with structured outputs: one
    `output_config` holding effort `low` and a closed JSON schema (label,
    confidence), validated with pydantic; `max_tokens` 256, no sampling
    parameters. Score is the signed confidence. A refusal, empty output or
    output that fails the schema becomes a failure. Rate-limit, status and
    connection errors are counted and re-raised, and the CLI prints the spend
    so far before the error propagates. Missing credentials on the first call
    (a 401, or the SDK's "could not resolve authentication" error) become
    `ModelUnavailable`; FinBERT weights that cannot be loaded do too. Prices
    and training cutoffs live in `MODEL_CARDS` with their source; cost is
    computed from `response.usage`.
- `signals/sentiment.py`: `SentimentSignal(model, min_docs=1)` averages
  document scores per ticker per session. Documents are assigned by
  `knowledge_time` to the first session whose close is at or after it (as in
  `document_counts`). The text is read from the documents' `text` column. Each
  distinct text is classified once and cached. Cutoff guard: when the model
  declares `training_cutoff`, documents with `event_time` on or before that date
  (UTC) are excluded; `last_stats` reports how many, plus failures.
- `audit/cutoff.py`: `model_cutoff_check(signal, start)` returns a
  `ModelCutoffSummary` (model id, cutoff, source, audit start, passed) for a
  signal whose `model` declares a cutoff, else None. `audit_signal` attaches it
  as `AuditReport.model_cutoff` (optional; older report JSON still validates)
  and drops the "Model memory" item from checks not run. Passed means the audit
  period starts after the cutoff. In `decide_verdict`, a failed check turns
  EDGE_SURVIVES into INCONCLUSIVE and adds the reason; NO_EDGE and INCONCLUSIVE
  keep their verdict with the reason added. Shown in the Markdown report card
  and on the site report page only when present.
- `sentiment/eval.py` (pure): accuracy, per-class precision/recall/F1,
  macro-F1, confusion matrix, seconds and USD per 1k documents. Failed
  documents form a fourth predicted column, `failed`: they count as wrong and
  as missed for their true class. `sentiment/labelled.py` reads `.csv`
  (`text,label`) or `.jsonl`; `--limit N` samples with
  `np.random.default_rng(seed)`.
- `sigaudit eval-sentiment --labelled PATH --model finbert|claude
  [--claude-model ID] [--limit N] [--seed 0] [--out reports/sentiment] [--yes]`.
  Missing labelled file or unavailable model: prints `SKIPPED ...`, exits 0,
  writes nothing. Paid models print an estimate first (characters / 4 input
  tokens plus `max_tokens` output tokens per document, no API call) and need
  `--yes`. Writes `sentiment_eval_<model>.json` and `.md` under
  `reports/sentiment/`, a subdirectory so the site, which reads every
  `reports/*.json` as an audit report, is not affected.
- The labelled set is not shipped. Intended set: Financial PhraseBank (Malo et
  al. 2014, CC BY-NC-SA 3.0), placed at `data/labelled/financial_phrasebank.csv`
  by the user (`data/labelled/` is gitignored).

- `sigaudit fetch-phrasebank` / `make labelled-phrasebank`
  (`data/adapters/phrasebank.py`): downloads the original Financial PhraseBank
  zip from the Hugging Face dataset `takala/financial_phrasebank` into gitignored
  `data/labelled/raw/`, parses `sentence@label` lines (Latin-1, split on the last
  `@`; a malformed line raises) and writes one agreement subset (default: all
  annotators agree) as `text,label` CSV. The data is never committed.
- Models declare `trained_on` (FinBERT: `financial_phrasebank`). When the
  labelled set's id (`--labelled-set-id`, default the file stem) is one of them,
  the eval report carries an in-sample caveat at the top, in its JSON
  `caveats` and on the console.

### M6 — Launch
- README generated from report cards.
  - `sigaudit readme` (`make readme`) rewrites only the lines between
    `<!-- results:start (generated by `make readme`; do not edit by hand) -->` and
    `<!-- results:end -->` in README.md; everything else is left byte-for-byte.
    Missing or misordered markers are an error.
  - `sigaudit readme --check` (`make readme-check`, part of `make check`, and a CI
    step) writes nothing and exits 1 with a diff when the block is stale.
  - The block holds a verdict table (one row per top-level `reports/*.json`;
    `reports/sentiment/` is ignored), the planted-leak suite table with its
    caught/false-alarm summary (default seed), and a link to the public site.
    Forward-ledger numbers are not included; the site carries them.
  - Output is deterministic: no timestamps, rows sorted by signal then file name,
    cost columns sorted numerically. Rendering is pure (`site/readme.py`).
- Replication of one published result documented.
  - `docs/replications/sector_momentum.md`: pre-registered out-of-sample test of
    industry momentum (Moskowitz and Grinblatt 1999) with `momentum_6m` on the
    sector ETFs. The design was committed before the run; the result was added
    in a later commit. Reproduce with `make report-momentum-6m`.
- Posted to target communities.

## 5. Tooling

| Concern | Choice |
|---|---|
| Python | 3.11+ |
| Env and deps | uv, with a committed lockfile |
| Lint and format | ruff |
| Types | mypy (strict on `src/`) |
| Tests | pytest |
| CLI | typer |
| Config | pydantic-settings, `SIGAUDIT_` prefix |
| CI | GitHub Actions |

`sigaudit integrity` (`make integrity`, part of `make check` and CI) fails if a
committed result could have been hand-edited or produced out of order. It
checks that (1) each `reports/*.md` is byte for byte what its sibling JSON
renders to, (2) each audit verdict and its reasons recompute from the numbers
stored in that JSON with `decide_verdict`, (3) each `reports/sentiment/*.md`
re-renders and its accuracy, per-class precision/recall/F1, macro-F1 and
`n_docs` recompute from its confusion matrix, (4) the ledger and outcomes hash
chains verify, (5) each `docs/replications/*.md` design was first committed
strictly before the reports it links, and (6) each `reports/power/*.md`
re-renders from its JSON and the study's summaries recompute from its per-run
results. Check 5 needs full git history and fails
on a shallow clone, so CI checks out with `fetch-depth: 0`. CI also fails a
pull request that touches `records/` (written only by the ledger workflow) or
`legacy/` (frozen).

## 6. Known limitations of the scaffold

- One real-price report exists, for a price-only signal (momentum). No
  text-based signal has been audited on real data yet.
- Long-only top-k portfolio only.
- The forward ledger records price-only signals only. If yfinance has not
  published a session's bar when the daily job runs, that session is skipped
  and stays missing from the record; it cannot be added later.
- Reddit client is tested against a mocked transport, not the live API.
- No survivorship or model-memory checks yet.
- Engagement taken from an archive that stores one final value per post, stamped
  with the posting time, cannot be detected by the truncation test: removing
  the future removes nothing. Engagement must be collected as timestamped
  snapshots for the leak check to cover it.
