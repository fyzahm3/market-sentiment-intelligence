# Pre-registration: power study with a low-turnover signal

Written and committed before the study below was run. The commit that adds this
file comes before the commit that adds its report, so git history shows the
design was fixed first.

## The question

The first power study (`make report-power`, SPEC section 3.8) plants an edge in a score that changes quickly. In that study many runs passed
the permutation test but were not reported as an edge, because the portfolio's
Sharpe did not survive the 25 bps cost gate. That leaves a question open: how
small an edge can the audit detect when the signal trades less, so that costs
bind less?

## Design (fixed before running)

| Item | Choice | Why |
|---|---|---|
| Factor persistence | 0.99 a day (the first study used 0.95) | The only change. A trailing-return score over 126 sessions shares 125 of its 126 returns with the day before, so this is close to the `momentum_6m` signal's persistence, as 0.95 was chosen to match the 20-session signal |
| Universe sizes | 9, 30, 100 | Same as the first study |
| Planted ICs | 0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1 | Same as the first study |
| Runs per cell | 30 | Same as the first study |
| Sessions, permutations, trials | 6748, 200, 1 | Same as the first study |
| Seed | 0 | Same as the first study. Each run draws the same shocks in both, so the studies compare run for run |
| Costs and thresholds | The defaults in `audit/report.py` | The audit itself is what is being measured |
| Detection target | 80% of runs with verdict `EDGE_SURVIVES` | Same as the first study |

A single persistence value is tested. It was chosen before any run at 0.99 on
this grid, and no other value was tried.

## What will be reported

The minimum detectable planted IC at each universe size, the false-positive
count at zero edge, and the resulting turnover, whatever they are. The grid is
not changed afterwards: if the smallest or largest planted IC turns out to be
the answer, the report says so and the grid stays as it is.

With a slower factor, scores on neighbouring days are more alike, so there are
fewer independent bets and a zero-edge run can drift further from zero by
chance. More false positives than in the first study would be a real finding
about the audit and is reported as such.

## Reproduce

```bash
make report-power-low-turnover
```

Output: `reports/power/power_study_low_turnover.md` and its JSON.

## Result

Added in a later commit than the design above. With the slower factor the
smallest planted IC detected in at least 80% of runs is lower than in the first
study at every universe size, and the largest universe now detects a smaller
edge than the other two. There were false positives at zero edge at two of the
three sizes, where the first study had none; the counts and their intervals are
in the report. The figures are in
[reports/power/power_study_low_turnover.md](../../reports/power/power_study_low_turnover.md),
produced by `make report-power-low-turnover`. As pre-registered, the grid was not
changed after the result.
