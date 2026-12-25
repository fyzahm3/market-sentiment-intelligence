# Power study: how large an edge must be before the audit reports it

Synthetic data with a planted edge of known size. These numbers describe how sensitive the audit is; they say nothing about real markets or any real signal.

## What was planted

Each run builds a synthetic market of daily bars. The open-to-open return of ticker i from the open of t to the open of t+1 is

    r[t, i] = beta_i * m[t] + e[t, i] + edge * x[t-1, i]

where `m` is a common market factor, `e` is idiosyncratic noise and `x` is a per-ticker factor (AR(1), unit variance, independent across tickers). The close of session t reveals `x[t]` (`close = open * exp(reveal_scale * x)`), and the signal `open_to_close` scores each ticker by `log(close / open)`. It reads only prices known at the close of T, so it should pass the truncation test. A position decided at the close of t is entered at the open of t+1 and earns `r[t+1]`, which carries `edge * x[t]`.

`edge = idio_vol * IC / sqrt(1 - IC^2)`, so the planted IC is the cross-sectional correlation between the score and the idiosyncratic part of the return the backtest credits to it. The realised IC column is measured, not assumed: the mean over runs of the daily cross-sectional Spearman correlation between the score at T and the open-to-open return from T+1 to T+2.

## Parameters

- Sessions per run: 6748
- Runs per cell: 30
- Permutations per audit: 200 (smallest attainable p-value 0.0050; p-values are coarser than with more shuffles)
- Variants tried (`n_trials`, for the deflated Sharpe): 1
- Portfolio: long-only, equal weight in the top third of the universe (top_k = round(tickers / 3))
- Costs: 0, 10, 25 bps; verdict thresholds as in every audit: p_edge 0.05, p_no_edge 0.2, deflated Sharpe 0.95, base cost 10 bps, stress cost 25 bps
- Market factor: daily vol 0.01, daily drift 0.0003; betas uniform on [0.8, 1.2]
- Idiosyncratic daily vol: 0.008
- Factor persistence (AR(1)): 0.99; reveal scale: 0.005
- Returns are Gaussian: no fat tails, volatility clustering or regime changes
- Seed 0. Each run's market and permutation seeds come from (seed, tickers, run), so every strength in a run sees the same noise and factor path
- The full `audit_signal` pipeline ran on every run, leak test included

## How this variant differs

This study changes the synthetic market of the default power study:

- `persistence`: 0.99 (default 0.95)

Mean daily turnover of the top-k portfolio, over all runs of each size. Costs are charged on turnover, so this sets how hard the cost gates bind:

- 9 tickers: 0.1497
- 30 tickers: 0.1415
- 100 tickers: 0.1318

## Results

Detection means the verdict was EDGE_SURVIVES. Interval: Wilson 95%. The p <= 0.05 column counts runs whose permutation test alone passed, whatever the verdict: the gap between it and Detected is the deflated-Sharpe and 25 bps cost gates.

| Tickers | Top k | Planted IC | Realised IC | Detected | Detection rate | 95% interval | p <= 0.05 | INCONCLUSIVE | NO_EDGE | LEAK_DETECTED | Sharpe 0 bps | Sharpe 10 bps | Sharpe 25 bps | Buy & hold Sharpe |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 3 | 0.0000 | +0.0000 | 0/30 | 0% | 0% to 11% | 0/30 | 5/30 | 25/30 | 0/30 | 0.44 | 0.23 | -0.09 | 0.47 |
| 9 | 3 | 0.0050 | +0.0044 | 3/30 | 10% | 3% to 26% | 4/30 | 13/30 | 14/30 | 0/30 | 0.50 | 0.29 | -0.03 | 0.47 |
| 9 | 3 | 0.0100 | +0.0086 | 10/30 | 33% | 19% to 51% | 15/30 | 14/30 | 6/30 | 0/30 | 0.56 | 0.35 | 0.03 | 0.48 |
| 9 | 3 | 0.0200 | +0.0173 | 20/30 | 67% | 49% to 81% | 30/30 | 10/30 | 0/30 | 0/30 | 0.68 | 0.47 | 0.14 | 0.48 |
| 9 | 3 | 0.0300 | +0.0258 | 28/30 | 93% | 79% to 98% | 30/30 | 2/30 | 0/30 | 0/30 | 0.80 | 0.58 | 0.26 | 0.48 |
| 9 | 3 | 0.0500 | +0.0429 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.03 | 0.82 | 0.50 | 0.49 |
| 9 | 3 | 0.0750 | +0.0642 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.33 | 1.11 | 0.79 | 0.50 |
| 9 | 3 | 0.1000 | +0.0857 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.62 | 1.41 | 1.09 | 0.51 |
| 30 | 10 | 0.0000 | -0.0002 | 1/30 | 3% | 1% to 17% | 2/30 | 6/30 | 23/30 | 0/30 | 0.43 | 0.21 | -0.12 | 0.44 |
| 30 | 10 | 0.0050 | +0.0044 | 6/30 | 20% | 10% to 37% | 16/30 | 19/30 | 5/30 | 0/30 | 0.50 | 0.28 | -0.05 | 0.44 |
| 30 | 10 | 0.0100 | +0.0090 | 14/30 | 47% | 30% to 64% | 28/30 | 16/30 | 0/30 | 0/30 | 0.56 | 0.34 | 0.02 | 0.44 |
| 30 | 10 | 0.0200 | +0.0181 | 23/30 | 77% | 59% to 88% | 30/30 | 7/30 | 0/30 | 0/30 | 0.69 | 0.47 | 0.15 | 0.44 |
| 30 | 10 | 0.0300 | +0.0272 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 0.82 | 0.60 | 0.28 | 0.44 |
| 30 | 10 | 0.0500 | +0.0455 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.08 | 0.87 | 0.54 | 0.44 |
| 30 | 10 | 0.0750 | +0.0684 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.41 | 1.20 | 0.87 | 0.44 |
| 30 | 10 | 0.1000 | +0.0912 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.74 | 1.53 | 1.20 | 0.44 |
| 100 | 33 | 0.0000 | -0.0002 | 1/30 | 3% | 1% to 17% | 2/30 | 2/30 | 27/30 | 0/30 | 0.47 | 0.26 | -0.05 | 0.48 |
| 100 | 33 | 0.0050 | +0.0045 | 15/30 | 50% | 33% to 67% | 27/30 | 14/30 | 1/30 | 0/30 | 0.54 | 0.33 | 0.02 | 0.48 |
| 100 | 33 | 0.0100 | +0.0091 | 21/30 | 70% | 52% to 83% | 30/30 | 9/30 | 0/30 | 0/30 | 0.61 | 0.40 | 0.09 | 0.48 |
| 100 | 33 | 0.0200 | +0.0185 | 27/30 | 90% | 74% to 97% | 30/30 | 3/30 | 0/30 | 0/30 | 0.74 | 0.54 | 0.23 | 0.48 |
| 100 | 33 | 0.0300 | +0.0278 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 0.88 | 0.67 | 0.36 | 0.48 |
| 100 | 33 | 0.0500 | +0.0466 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.16 | 0.95 | 0.64 | 0.48 |
| 100 | 33 | 0.0750 | +0.0699 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.50 | 1.29 | 0.98 | 0.48 |
| 100 | 33 | 0.1000 | +0.0934 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.85 | 1.64 | 1.33 | 0.48 |

Sharpe columns are means over runs of the annualised Sharpe of the top-k portfolio (net of costs at each level); buy & hold is the equal-weight basket.

## Minimum detectable edge

The smallest planted IC in the grid detected in at least 80% of runs.

- 9 tickers: planted IC 0.0300 (realised +0.0258), detected in 28/30 runs
- 30 tickers: planted IC 0.0300 (realised +0.0272), detected in 30/30 runs
- 100 tickers: planted IC 0.0200 (realised +0.0185), detected in 27/30 runs

## False positives at zero edge

Runs with no planted edge that still got EDGE_SURVIVES. The permutation threshold p <= 0.05 alone passes about 5% of no-edge runs by chance; the deflated-Sharpe and cost gates can only lower that.

- 9 tickers: 0/30 (0%, 95% interval 0% to 11%); NO_EDGE in 25/30
- 30 tickers: 1/30 (3%, 95% interval 1% to 17%); NO_EDGE in 23/30
- 100 tickers: 1/30 (3%, 95% interval 1% to 17%); NO_EDGE in 27/30

## How to read this against the real NO_EDGE verdicts

A real audit says NO_EDGE when the permutation p-value is above 0.2 or the Sharpe at 10 bps is not positive. The NO_EDGE column above is how often a run got that verdict; for planted ICs above zero, that is a real edge missed and labelled as none.

With 9 tickers, planted IC 0.0300 was the smallest grid edge detected in at least 80% of runs. In this synthetic market a NO_EDGE verdict on 9 tickers is evidence against edges of about that size or larger, and weak evidence about smaller ones.

With 9 tickers, by planted IC:

- 0.0050: EDGE_SURVIVES 3/30, INCONCLUSIVE 13/30, NO_EDGE 14/30; permutation p <= 0.05 in 4/30
- 0.0100: EDGE_SURVIVES 10/30, INCONCLUSIVE 14/30, NO_EDGE 6/30; permutation p <= 0.05 in 15/30
- 0.0200: EDGE_SURVIVES 20/30, INCONCLUSIVE 10/30, NO_EDGE 0/30; permutation p <= 0.05 in 30/30
- 0.0300: EDGE_SURVIVES 28/30, INCONCLUSIVE 2/30, NO_EDGE 0/30; permutation p <= 0.05 in 30/30
- 0.0500: EDGE_SURVIVES 30/30, INCONCLUSIVE 0/30, NO_EDGE 0/30; permutation p <= 0.05 in 30/30
- 0.0750: EDGE_SURVIVES 30/30, INCONCLUSIVE 0/30, NO_EDGE 0/30; permutation p <= 0.05 in 30/30
- 0.1000: EDGE_SURVIVES 30/30, INCONCLUSIVE 0/30, NO_EDGE 0/30; permutation p <= 0.05 in 30/30

The same signal on a larger universe, for comparison (minimum detectable planted IC): 30 tickers: 0.0300; 100 tickers: 0.0200.

Caveats: the market is Gaussian with one common factor, the edge is constant over time and the score carries it without error. Real returns have fat tails and changing correlations, and real edges come and go, which usually makes an edge of a given average IC harder to detect than here. Treat the minimum detectable IC here as optimistic for real data.

_This page evaluates the audit, not a signal. It is not investment advice._
