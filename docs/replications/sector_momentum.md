# Pre-registration: industry momentum on US sector ETFs

Written and committed before the audit below was run. The commit that adds this
file comes before the commit that adds its report, so git history shows the
design was fixed first.

## The published claim

Moskowitz and Grinblatt (1999), "Do Industries Explain Momentum?", *Journal of
Finance* 54(4), 1249–1290, doi:10.1111/0022-1082.00146.

What we verified from sources we could read:

- The abstract: the paper "documents a strong and prevalent momentum effect in
  industry components of stock returns"
  (<https://ideas.repec.org/a/bla/jfinan/v54y1999i4p1249-1290.html>).
- AQR's summary of the paper: it focuses on momentum over "intermediate
  investment horizons (6 to 12 months)"
  (<https://www.aqr.com/Insights/Research/Journal-Article/Do-Industries-Explain-Momentum>).

The full text was not available to us (the publisher and JSTOR refused the
request), so the paper's exact portfolio construction is **not verified** here.
This is therefore not an exact replication. It is an out-of-sample test of the
paper's central claim, that industries with high intermediate-horizon returns
keep outperforming, on later data and tradable instruments.

## Design (fixed before running)

| Item | Choice | Why |
|---|---|---|
| Universe | `universes/us_sector_etfs.txt`: the nine original Select Sector SPDR ETFs | Free daily data; industry portfolios you can trade |
| Signal | `momentum_6m`: trailing close-to-close return over 126 sessions (about six months), no skipped month | The short end of the paper's 6–12 month horizon; one choice, made before seeing any result |
| Portfolio | Top 3 of 9, equal weight, long-only | The engine's standard convention; same as the 20-session momentum report |
| Execution | Decide at the close of T, trade at the open of T+1, rebalance daily | The engine's fixed convention (CLAUDE.md rule 5) |
| Period | 2000-01-01 to 2026-10-31 | Same window and price data as the first report |
| Costs | 0, 10 and 25 bps on turnover | The engine's standard sensitivity |
| Permutations | 500, seed 0 | Same as the first report |
| `n_trials` | 2 | Second momentum variant tried on this universe (the 20-session one was the first), so the deflated Sharpe accounts for both |

Differences from the paper that we know of: ETFs instead of stock-level industry
portfolios; nine sectors; a sample period that starts after the paper's ends;
long-only with daily rebalancing; no short leg. Any result speaks to the claim
on this instrument set, not to the paper's own numbers.

## What counts as replicated

The claim is supported here only if the report's verdict is `EDGE_SURVIVES`,
which needs no leak, a permutation p-value and deflated Sharpe within the
thresholds in `audit/report.py`, and a Sharpe that survives 25 bps costs.
`NO_EDGE` or `INCONCLUSIVE` means it was not reproduced on this data. Whatever
the verdict, it is reported unchanged, and the parameters are not tuned
afterwards.

## Reproduce

```bash
make report-momentum-6m
```

The signal is also added to the forward ledger, so it keeps a live record from
the day it is added.

## Result

Added in a later commit than the design above. The verdict is `NO_EDGE`:
the claim was **not reproduced** on this data. The figures, reasons and data
checks are in
[reports/momentum_6m_us_sector_etfs.md](../../reports/momentum_6m_us_sector_etfs.md),
produced by `make report-momentum-6m` on the same price file as the 20-session
momentum report. As pre-registered, no parameter was changed after the result.
