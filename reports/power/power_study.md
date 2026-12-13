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
- Factor persistence (AR(1)): 0.95; reveal scale: 0.005
- Returns are Gaussian: no fat tails, volatility clustering or regime changes
- Seed 0. Each run's market and permutation seeds come from (seed, tickers, run), so every strength in a run sees the same noise and factor path
- The full `audit_signal` pipeline ran on every run, leak test included

## Results

Detection means the verdict was EDGE_SURVIVES. Interval: Wilson 95%. The p <= 0.05 column counts runs whose permutation test alone passed, whatever the verdict: the gap between it and Detected is the deflated-Sharpe and 25 bps cost gates.

| Tickers | Top k | Planted IC | Realised IC | Detected | Detection rate | 95% interval | p <= 0.05 | INCONCLUSIVE | NO_EDGE | LEAK_DETECTED | Sharpe 0 bps | Sharpe 10 bps | Sharpe 25 bps | Buy & hold Sharpe |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 3 | 0.0000 | -0.0004 | 0/30 | 0% | 0% to 11% | 4/30 | 5/30 | 25/30 | 0/30 | 0.45 | 0.00 | -0.68 | 0.47 |
| 9 | 3 | 0.0050 | +0.0039 | 0/30 | 0% | 0% to 11% | 6/30 | 9/30 | 21/30 | 0/30 | 0.51 | 0.06 | -0.62 | 0.47 |
| 9 | 3 | 0.0100 | +0.0082 | 0/30 | 0% | 0% to 11% | 18/30 | 18/30 | 12/30 | 0/30 | 0.57 | 0.12 | -0.56 | 0.47 |
| 9 | 3 | 0.0200 | +0.0168 | 0/30 | 0% | 0% to 11% | 30/30 | 26/30 | 4/30 | 0/30 | 0.69 | 0.23 | -0.45 | 0.48 |
| 9 | 3 | 0.0300 | +0.0253 | 1/30 | 3% | 1% to 17% | 30/30 | 29/30 | 0/30 | 0/30 | 0.80 | 0.35 | -0.33 | 0.48 |
| 9 | 3 | 0.0500 | +0.0425 | 11/30 | 37% | 22% to 54% | 30/30 | 19/30 | 0/30 | 0/30 | 1.03 | 0.58 | -0.10 | 0.48 |
| 9 | 3 | 0.0750 | +0.0639 | 25/30 | 83% | 66% to 93% | 30/30 | 5/30 | 0/30 | 0/30 | 1.32 | 0.87 | 0.19 | 0.48 |
| 9 | 3 | 0.1000 | +0.0853 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.61 | 1.16 | 0.48 | 0.49 |
| 30 | 10 | 0.0000 | +0.0001 | 0/30 | 0% | 0% to 11% | 1/30 | 2/30 | 28/30 | 0/30 | 0.43 | -0.03 | -0.71 | 0.44 |
| 30 | 10 | 0.0050 | +0.0047 | 0/30 | 0% | 0% to 11% | 16/30 | 13/30 | 17/30 | 0/30 | 0.49 | 0.04 | -0.65 | 0.44 |
| 30 | 10 | 0.0100 | +0.0093 | 0/30 | 0% | 0% to 11% | 28/30 | 21/30 | 9/30 | 0/30 | 0.56 | 0.10 | -0.58 | 0.44 |
| 30 | 10 | 0.0200 | +0.0184 | 0/30 | 0% | 0% to 11% | 30/30 | 29/30 | 1/30 | 0/30 | 0.69 | 0.23 | -0.45 | 0.44 |
| 30 | 10 | 0.0300 | +0.0276 | 1/30 | 3% | 1% to 17% | 30/30 | 29/30 | 0/30 | 0/30 | 0.82 | 0.36 | -0.32 | 0.44 |
| 30 | 10 | 0.0500 | +0.0459 | 11/30 | 37% | 22% to 54% | 30/30 | 19/30 | 0/30 | 0/30 | 1.08 | 0.63 | -0.06 | 0.44 |
| 30 | 10 | 0.0750 | +0.0688 | 29/30 | 97% | 83% to 99% | 30/30 | 1/30 | 0/30 | 0/30 | 1.41 | 0.95 | 0.27 | 0.44 |
| 30 | 10 | 0.1000 | +0.0918 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.74 | 1.29 | 0.60 | 0.44 |
| 100 | 33 | 0.0000 | -0.0001 | 0/30 | 0% | 0% to 11% | 1/30 | 3/30 | 27/30 | 0/30 | 0.47 | 0.03 | -0.65 | 0.48 |
| 100 | 33 | 0.0050 | +0.0046 | 0/30 | 0% | 0% to 11% | 28/30 | 22/30 | 8/30 | 0/30 | 0.54 | 0.10 | -0.58 | 0.48 |
| 100 | 33 | 0.0100 | +0.0092 | 0/30 | 0% | 0% to 11% | 30/30 | 25/30 | 5/30 | 0/30 | 0.61 | 0.16 | -0.51 | 0.48 |
| 100 | 33 | 0.0200 | +0.0186 | 0/30 | 0% | 0% to 11% | 30/30 | 29/30 | 1/30 | 0/30 | 0.75 | 0.30 | -0.37 | 0.48 |
| 100 | 33 | 0.0300 | +0.0280 | 3/30 | 10% | 3% to 26% | 30/30 | 27/30 | 0/30 | 0/30 | 0.89 | 0.44 | -0.23 | 0.48 |
| 100 | 33 | 0.0500 | +0.0467 | 17/30 | 57% | 39% to 73% | 30/30 | 13/30 | 0/30 | 0/30 | 1.16 | 0.71 | 0.04 | 0.48 |
| 100 | 33 | 0.0750 | +0.0701 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.51 | 1.06 | 0.38 | 0.48 |
| 100 | 33 | 0.1000 | +0.0936 | 30/30 | 100% | 89% to 100% | 30/30 | 0/30 | 0/30 | 0/30 | 1.85 | 1.40 | 0.73 | 0.48 |

Sharpe columns are means over runs of the annualised Sharpe of the top-k portfolio (net of costs at each level); buy & hold is the equal-weight basket.

## Minimum detectable edge

The smallest planted IC in the grid detected in at least 80% of runs.

- 9 tickers: planted IC 0.0750 (realised +0.0639), detected in 25/30 runs
- 30 tickers: planted IC 0.0750 (realised +0.0688), detected in 29/30 runs
- 100 tickers: planted IC 0.0750 (realised +0.0701), detected in 30/30 runs

## False positives at zero edge

Runs with no planted edge that still got EDGE_SURVIVES. The permutation threshold p <= 0.05 alone passes about 5% of no-edge runs by chance; the deflated-Sharpe and cost gates can only lower that.

- 9 tickers: 0/30 (0%, 95% interval 0% to 11%); NO_EDGE in 25/30
- 30 tickers: 0/30 (0%, 95% interval 0% to 11%); NO_EDGE in 28/30
- 100 tickers: 0/30 (0%, 95% interval 0% to 11%); NO_EDGE in 27/30

## How to read this against the real NO_EDGE verdicts

A real audit says NO_EDGE when the permutation p-value is above 0.2 or the Sharpe at 10 bps is not positive. The NO_EDGE column above is how often a run got that verdict; for planted ICs above zero, that is a real edge missed and labelled as none.

With 9 tickers, planted IC 0.0750 was the smallest grid edge detected in at least 80% of runs. In this synthetic market a NO_EDGE verdict on 9 tickers is evidence against edges of about that size or larger, and weak evidence about smaller ones.

With 9 tickers, by planted IC:

- 0.0050: EDGE_SURVIVES 0/30, INCONCLUSIVE 9/30, NO_EDGE 21/30; permutation p <= 0.05 in 6/30
- 0.0100: EDGE_SURVIVES 0/30, INCONCLUSIVE 18/30, NO_EDGE 12/30; permutation p <= 0.05 in 18/30
- 0.0200: EDGE_SURVIVES 0/30, INCONCLUSIVE 26/30, NO_EDGE 4/30; permutation p <= 0.05 in 30/30
- 0.0300: EDGE_SURVIVES 1/30, INCONCLUSIVE 29/30, NO_EDGE 0/30; permutation p <= 0.05 in 30/30
- 0.0500: EDGE_SURVIVES 11/30, INCONCLUSIVE 19/30, NO_EDGE 0/30; permutation p <= 0.05 in 30/30
- 0.0750: EDGE_SURVIVES 25/30, INCONCLUSIVE 5/30, NO_EDGE 0/30; permutation p <= 0.05 in 30/30
- 0.1000: EDGE_SURVIVES 30/30, INCONCLUSIVE 0/30, NO_EDGE 0/30; permutation p <= 0.05 in 30/30

The same signal on a larger universe, for comparison (minimum detectable planted IC): 30 tickers: 0.0750; 100 tickers: 0.0750.

Caveats: the market is Gaussian with one common factor, the edge is constant over time and the score carries it without error. Real returns have fat tails and changing correlations, and real edges come and go, which usually makes an edge of a given average IC harder to detect than here. Treat the minimum detectable IC here as optimistic for real data.

_This page evaluates the audit, not a signal. It is not investment advice._
