"""Power study: how large an honest edge has to be before the audit reports it.

For each universe size and planted edge strength, the full ``audit_signal``
pipeline (truncation test, backtests at every cost level, permutation test,
deflated Sharpe, verdict) runs on ``runs`` independent synthetic markets from
``data.synthetic.factor_market``. The signal is ``OpenToCloseSignal``, whose
score is exactly the planted factor. A zero strength measures how often the
audit reports an edge that is not there.

Pure: no I/O. The caller may pass a parallel ``map`` (each run is independent
and seeded from the study seed, the universe size and the run number, so the
result does not depend on the order runs execute in).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, field_validator

from signal_audit.audit.backtest import rank_ic
from signal_audit.audit.report import Thresholds, Verdict, decide_verdict
from signal_audit.audit.runner import audit_signal
from signal_audit.data.synthetic import FactorMarketParams, factor_market
from signal_audit.signals.base import align_scores
from signal_audit.signals.examples import OpenToCloseSignal

DEFAULT_UNIVERSE_SIZES = (9, 30, 100)
DEFAULT_PLANTED_ICS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1)
# Sessions in the real sector-ETF audits (reports/momentum_us_sector_etfs.json).
REAL_AUDIT_SESSIONS = 6748
WILSON_Z = 1.959963984540054  # two-sided 95%
VERDICT_ORDER = (
    Verdict.EDGE_SURVIVES,
    Verdict.INCONCLUSIVE,
    Verdict.NO_EDGE,
    Verdict.LEAK_DETECTED,
)


def top_k_for(n_tickers: int) -> int:
    """Hold the top third of the universe, as top 3 of 9 does in the real audits."""
    return max(1, round(n_tickers / 3))


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n < 1:
        raise ValueError("need at least one trial")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    phat = successes / n
    denominator = 1.0 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denominator
    half = z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denominator
    # At 0 or n successes the bound is exactly 0 or 1; the formula leaves float dust.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def run_seeds(seed: int, n_tickers: int, run: int) -> tuple[int, int]:
    """(market seed, permutation seed) for one run.

    Independent of the edge strength, so every strength in a run sees the
    same market noise and factor path (common random numbers).
    """
    market, permutation = np.random.SeedSequence([seed, n_tickers, run]).generate_state(2)
    return int(market), int(permutation)


class PowerConfig(BaseModel):
    seed: int = 0
    runs: int = 30
    n_permutations: int = 200
    n_sessions: int = REAL_AUDIT_SESSIONS
    n_trials: int = 1
    universe_sizes: list[int] = list(DEFAULT_UNIVERSE_SIZES)
    planted_ics: list[float] = list(DEFAULT_PLANTED_ICS)
    reference_n_tickers: int = 9
    detection_target: float = 0.8
    market: FactorMarketParams = FactorMarketParams()
    thresholds: Thresholds = Thresholds()

    @field_validator("universe_sizes", "planted_ics")
    @classmethod
    def _no_duplicates(cls, values: list[float]) -> list[float]:
        # A repeated grid value would pool the same seeded runs twice into one cell.
        if len(set(values)) != len(values):
            raise ValueError(f"grid values must be unique, got {values}")
        return values

    def cost_keys(self) -> list[str]:
        t = self.thresholds
        return [f"{c:g}" for c in sorted({0.0, t.base_cost_bps, t.stress_cost_bps})]


class PowerRun(BaseModel):
    run: int
    market_seed: int
    permutation_seed: int
    verdict: Verdict
    leak_passed: bool
    realised_ic: float
    permutation_p_value: float | None
    deflated_sharpe: float | None
    sharpe_by_cost_bps: dict[str, float]
    mean_daily_turnover: float
    buy_and_hold_sharpe: float


class PowerCell(BaseModel):
    n_tickers: int
    top_k: int
    planted_ic: float
    verdict_counts: dict[str, int]
    permutation_passes: int  # runs with permutation p <= p_edge, whatever the verdict
    detection_rate: float
    detection_ci_low: float
    detection_ci_high: float
    mean_realised_ic: float
    mean_sharpe_by_cost_bps: dict[str, float]
    mean_buy_and_hold_sharpe: float
    runs: list[PowerRun]

    @property
    def n_runs(self) -> int:
        return len(self.runs)

    def count(self, verdict: Verdict) -> int:
        return self.verdict_counts.get(verdict.value, 0)


@dataclass(frozen=True)
class PowerTask:
    config: PowerConfig
    n_tickers: int
    planted_ic: float
    run: int


def simulate_run(task: PowerTask) -> PowerRun:
    """One synthetic market, one full audit."""
    config = task.config
    market_seed, permutation_seed = run_seeds(config.seed, task.n_tickers, task.run)
    data = factor_market(
        config.n_sessions,
        task.n_tickers,
        planted_ic=task.planted_ic,
        seed=market_seed,
        params=config.market,
    )
    signal = OpenToCloseSignal()
    report = audit_signal(
        signal,
        data,
        top_k=top_k_for(task.n_tickers),
        n_trials=config.n_trials,
        n_permutations=config.n_permutations,
        seed=permutation_seed,
        thresholds=config.thresholds,
    )
    ic = rank_ic(align_scores(signal.compute(data), data), data)
    perf = report.performance_by_cost_bps
    turnover = perf["0"].mean_daily_turnover
    return PowerRun(
        run=task.run,
        market_seed=market_seed,
        permutation_seed=permutation_seed,
        verdict=report.verdict,
        leak_passed=report.leak.passed,
        realised_ic=float(ic.mean()),
        permutation_p_value=report.permutation_p_value,
        deflated_sharpe=report.deflated_sharpe,
        sharpe_by_cost_bps={key: p.sharpe for key, p in perf.items()},
        mean_daily_turnover=0.0 if turnover is None else turnover,
        buy_and_hold_sharpe=report.buy_and_hold.sharpe,
    )


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items)


def summarize_cell(
    n_tickers: int,
    planted_ic: float,
    runs: Sequence[PowerRun],
    cost_keys: Sequence[str],
    p_edge: float,
) -> PowerCell:
    """Counts, detection rate with its Wilson interval, and means, from the runs alone."""
    if not runs:
        raise ValueError("a cell needs at least one run")
    counts = {v.value: sum(r.verdict is v for r in runs) for v in VERDICT_ORDER}
    detected = counts[Verdict.EDGE_SURVIVES.value]
    low, high = wilson_interval(detected, len(runs))
    return PowerCell(
        n_tickers=n_tickers,
        top_k=top_k_for(n_tickers),
        planted_ic=planted_ic,
        verdict_counts=counts,
        permutation_passes=sum(
            r.permutation_p_value is not None and r.permutation_p_value <= p_edge for r in runs
        ),
        detection_rate=detected / len(runs),
        detection_ci_low=low,
        detection_ci_high=high,
        mean_realised_ic=_mean(r.realised_ic for r in runs),
        mean_sharpe_by_cost_bps={
            k: _mean(r.sharpe_by_cost_bps[k] for r in runs) for k in cost_keys
        },
        mean_buy_and_hold_sharpe=_mean(r.buy_and_hold_sharpe for r in runs),
        runs=list(runs),
    )


def minimum_detectable(cells: Sequence[PowerCell], target: float) -> dict[str, float | None]:
    """Per universe size, the smallest planted IC whose detection rate is at least ``target``."""
    result: dict[str, float | None] = {}
    for n in sorted({c.n_tickers for c in cells}):
        hits = [c.planted_ic for c in cells if c.n_tickers == n and c.detection_rate >= target]
        result[str(n)] = min(hits) if hits else None
    return result


def _tasks(config: PowerConfig) -> list[PowerTask]:
    return [
        PowerTask(config, n, ic, run)
        for n in config.universe_sizes
        for ic in config.planted_ics
        for run in range(config.runs)
    ]


MapFn = Callable[[Callable[[PowerTask], PowerRun], Iterable[PowerTask]], Iterator[PowerRun]]


def run_power_study(
    config: PowerConfig,
    map_fn: MapFn = map,
    progress: Callable[[int, int], None] | None = None,
) -> PowerStudy:
    """Run every (universe size, strength, run) audit and assemble the study.

    ``map_fn`` must return results in task order, as ``map`` and
    ``Executor.map`` do. ``progress`` is called with (done, total).
    """
    if config.runs < 1:
        raise ValueError("runs must be at least 1")
    if not config.universe_sizes or not config.planted_ics:
        raise ValueError("the grid needs at least one universe size and one strength")
    tasks = _tasks(config)
    runs: dict[tuple[int, float], list[PowerRun]] = {}
    for done, (task, result) in enumerate(zip(tasks, map_fn(simulate_run, tasks), strict=True)):
        runs.setdefault((task.n_tickers, task.planted_ic), []).append(result)
        if progress is not None:
            progress(done + 1, len(tasks))
    keys = config.cost_keys()
    cells = [
        summarize_cell(n, ic, runs[(n, ic)], keys, config.thresholds.p_edge)
        for n in config.universe_sizes
        for ic in config.planted_ics
    ]
    return PowerStudy(
        config=config,
        cells=cells,
        minimum_detectable_ic=minimum_detectable(cells, config.detection_target),
    )


def _pct(x: float) -> str:
    return f"{x:.0%}"


def _ic(x: float) -> str:
    return f"{x:.4f}"


class PowerStudy(BaseModel):
    config: PowerConfig
    cells: list[PowerCell]
    minimum_detectable_ic: dict[str, float | None]

    def recomputed(self) -> PowerStudy:
        """The study rebuilt from its config and stored per-run results alone."""
        keys = self.config.cost_keys()
        p_edge = self.config.thresholds.p_edge
        cells = [
            summarize_cell(c.n_tickers, c.planted_ic, c.runs, keys, p_edge) for c in self.cells
        ]
        return PowerStudy(
            config=self.config,
            cells=cells,
            minimum_detectable_ic=minimum_detectable(cells, self.config.detection_target),
        )

    def run_verdict_problems(self) -> list[str]:
        """Runs whose stored verdict does not follow from their stored statistics."""
        t = self.config.thresholds
        base, stress = f"{t.base_cost_bps:g}", f"{t.stress_cost_bps:g}"
        problems = []
        for c in self.cells:
            for r in c.runs:
                where = f"{c.n_tickers} tickers, IC {c.planted_ic}, run {r.run}"
                try:
                    verdict, _ = decide_verdict(
                        leak_passed=r.leak_passed,
                        permutation_p_value=r.permutation_p_value,
                        deflated_sharpe=r.deflated_sharpe,
                        sharpe_base_cost=r.sharpe_by_cost_bps[base],
                        sharpe_stress_cost=r.sharpe_by_cost_bps[stress],
                        thresholds=t,
                    )
                except (KeyError, ValueError) as error:
                    problems.append(f"{where}: cannot recompute verdict ({error!r})")
                    continue
                if verdict != r.verdict:
                    problems.append(
                        f"{where}: stored verdict {r.verdict.value} but its numbers give "
                        f"{verdict.value}"
                    )
        return problems

    def cell(self, n_tickers: int, planted_ic: float) -> PowerCell | None:
        for c in self.cells:
            if c.n_tickers == n_tickers and c.planted_ic == planted_ic:
                return c
        return None

    def _size_cells(self, n_tickers: int) -> list[PowerCell]:
        return sorted(
            (c for c in self.cells if c.n_tickers == n_tickers), key=lambda c: c.planted_ic
        )

    def to_markdown(self) -> str:
        cfg = self.config
        m = cfg.market
        t = cfg.thresholds
        keys = cfg.cost_keys()
        sizes = sorted({c.n_tickers for c in self.cells})
        target = _pct(cfg.detection_target)
        lines = [
            "# Power study: how large an edge must be before the audit reports it",
            "",
            "Synthetic data with a planted edge of known size. These numbers describe how "
            "sensitive the audit is; they say nothing about real markets or any real signal.",
            "",
            "## What was planted",
            "",
            "Each run builds a synthetic market of daily bars. The open-to-open return of "
            "ticker i from the open of t to the open of t+1 is",
            "",
            "    r[t, i] = beta_i * m[t] + e[t, i] + edge * x[t-1, i]",
            "",
            "where `m` is a common market factor, `e` is idiosyncratic noise and `x` is a "
            "per-ticker factor (AR(1), unit variance, independent across tickers). The close "
            "of session t reveals `x[t]` (`close = open * exp(reveal_scale * x)`), and the "
            "signal `open_to_close` scores each ticker by `log(close / open)`. It reads only "
            "prices known at the close of T, so it should pass the truncation test. A position "
            "decided at the close of t is entered at the open of t+1 and earns `r[t+1]`, which "
            "carries `edge * x[t]`.",
            "",
            "`edge = idio_vol * IC / sqrt(1 - IC^2)`, so the planted IC is the cross-sectional "
            "correlation between the score and the idiosyncratic part of the return the "
            "backtest credits to it. The realised IC column is measured, not assumed: the mean "
            "over runs of the daily cross-sectional Spearman correlation between the score at T "
            "and the open-to-open return from T+1 to T+2.",
            "",
            "## Parameters",
            "",
            f"- Sessions per run: {cfg.n_sessions}",
            f"- Runs per cell: {cfg.runs}",
            f"- Permutations per audit: {cfg.n_permutations} (smallest attainable p-value "
            f"{1 / (cfg.n_permutations + 1):.4f}; p-values are coarser than with more shuffles)",
            f"- Variants tried (`n_trials`, for the deflated Sharpe): {cfg.n_trials}",
            "- Portfolio: long-only, equal weight in the top third of the universe "
            "(top_k = round(tickers / 3))",
            f"- Costs: {', '.join(keys)} bps; verdict thresholds as in every audit: "
            f"p_edge {t.p_edge}, p_no_edge {t.p_no_edge}, deflated Sharpe "
            f"{t.deflated_sharpe_edge}, base cost {t.base_cost_bps:g} bps, stress cost "
            f"{t.stress_cost_bps:g} bps",
            f"- Market factor: daily vol {m.market_vol}, daily drift {m.market_drift}; "
            f"betas uniform on [{m.beta_low}, {m.beta_high}]",
            f"- Idiosyncratic daily vol: {m.idio_vol}",
            f"- Factor persistence (AR(1)): {m.persistence}; reveal scale: {m.reveal_scale}",
            "- Returns are Gaussian: no fat tails, volatility clustering or regime changes",
            f"- Seed {cfg.seed}. Each run's market and permutation seeds come from (seed, "
            "tickers, run), so every strength in a run sees the same noise and factor path",
            "- The full `audit_signal` pipeline ran on every run, leak test included",
            "",
            *self._variant_lines(sizes),
            "## Results",
            "",
            "Detection means the verdict was EDGE_SURVIVES. Interval: Wilson 95%. "
            f"The p <= {t.p_edge} column counts runs whose permutation test alone passed, "
            "whatever the verdict: the gap between it and Detected is the deflated-Sharpe and "
            f"{t.stress_cost_bps:g} bps cost gates.",
            "",
            "| Tickers | Top k | Planted IC | Realised IC | Detected | Detection rate "
            f"| 95% interval | p <= {t.p_edge} | INCONCLUSIVE | NO_EDGE | LEAK_DETECTED "
            + " ".join(f"| Sharpe {k} bps" for k in keys)
            + " | Buy & hold Sharpe |",
            "|" + "---:|" * (12 + len(keys)),
        ]
        for c in sorted(self.cells, key=lambda c: (c.n_tickers, c.planted_ic)):
            n = c.n_runs
            lines.append(
                f"| {c.n_tickers} | {c.top_k} | {_ic(c.planted_ic)} | {c.mean_realised_ic:+.4f} "
                f"| {c.count(Verdict.EDGE_SURVIVES)}/{n} | {_pct(c.detection_rate)} "
                f"| {_pct(c.detection_ci_low)} to {_pct(c.detection_ci_high)} "
                f"| {c.permutation_passes}/{n} "
                f"| {c.count(Verdict.INCONCLUSIVE)}/{n} | {c.count(Verdict.NO_EDGE)}/{n} "
                f"| {c.count(Verdict.LEAK_DETECTED)}/{n} "
                + " ".join(f"| {c.mean_sharpe_by_cost_bps[k]:.2f}" for k in keys)
                + f" | {c.mean_buy_and_hold_sharpe:.2f} |"
            )
        lines += [
            "",
            "Sharpe columns are means over runs of the annualised Sharpe of the top-k "
            "portfolio (net of costs at each level); buy & hold is the equal-weight basket.",
            "",
            "## Minimum detectable edge",
            "",
            f"The smallest planted IC in the grid detected in at least {target} of runs.",
            "",
        ]
        for n in sizes:
            mde = self.minimum_detectable_ic.get(str(n))
            if mde is None:
                best = max(self._size_cells(n), key=lambda c: (c.detection_rate, c.planted_ic))
                lines.append(
                    f"- {n} tickers: not reached in grid (highest detection rate "
                    f"{_pct(best.detection_rate)} at planted IC {_ic(best.planted_ic)})"
                )
            else:
                hit = self.cell(n, mde)
                assert hit is not None
                lines.append(
                    f"- {n} tickers: planted IC {_ic(mde)} (realised {hit.mean_realised_ic:+.4f}), "
                    f"detected in {hit.count(Verdict.EDGE_SURVIVES)}/{hit.n_runs} runs"
                )
        lines += self._false_positive_lines(sizes)
        lines += self._reading_lines(sizes)
        lines += [
            "",
            "_This page evaluates the audit, not a signal. It is not investment advice._",
            "",
        ]
        return "\n".join(lines)

    def _variant_lines(self, sizes: Sequence[int]) -> list[str]:
        """What differs from the default market, and the turnover that results. Empty if nothing."""
        defaults = FactorMarketParams().model_dump()
        changed = {k: v for k, v in self.config.market.model_dump().items() if v != defaults[k]}
        if not changed:
            return []
        lines = [
            "## How this variant differs",
            "",
            "This study changes the synthetic market of the default power study:",
            "",
            *(f"- `{k}`: {v} (default {defaults[k]})" for k, v in changed.items()),
            "",
            "Mean daily turnover of the top-k portfolio, over all runs of each size. Costs are "
            "charged on turnover, so this sets how hard the cost gates bind:",
            "",
        ]
        for n in sizes:
            turnover = _mean(r.mean_daily_turnover for c in self._size_cells(n) for r in c.runs)
            lines.append(f"- {n} tickers: {turnover:.4f}")
        return [*lines, ""]

    def _false_positive_lines(self, sizes: Sequence[int]) -> list[str]:
        lines = ["", "## False positives at zero edge", ""]
        zero = [self.cell(n, 0.0) for n in sizes]
        if not any(zero):
            return [
                *lines,
                "Zero edge was not in the grid, so the false-positive rate was not measured.",
            ]
        lines.append(
            "Runs with no planted edge that still got EDGE_SURVIVES. The permutation threshold "
            f"p <= {self.config.thresholds.p_edge} alone passes about "
            f"{_pct(self.config.thresholds.p_edge)} of no-edge runs by chance; the "
            "deflated-Sharpe and cost gates can only lower that."
        )
        lines.append("")
        for n, c in zip(sizes, zero, strict=True):
            if c is None:
                continue
            k = c.count(Verdict.EDGE_SURVIVES)
            lines.append(
                f"- {n} tickers: {k}/{c.n_runs} ({_pct(c.detection_rate)}, 95% interval "
                f"{_pct(c.detection_ci_low)} to {_pct(c.detection_ci_high)}); NO_EDGE in "
                f"{c.count(Verdict.NO_EDGE)}/{c.n_runs}"
            )
        return lines

    def _reading_lines(self, sizes: Sequence[int]) -> list[str]:
        cfg = self.config
        t = cfg.thresholds
        ref = cfg.reference_n_tickers
        lines = [
            "",
            "## How to read this against the real NO_EDGE verdicts",
            "",
            f"A real audit says NO_EDGE when the permutation p-value is above {t.p_no_edge} or "
            f"the Sharpe at {t.base_cost_bps:g} bps is not positive. The NO_EDGE column above "
            "is how often a run got that verdict; for planted ICs above zero, that is a real edge "
            "missed and labelled as none.",
            "",
        ]
        if ref not in sizes:
            return [*lines, f"The {ref}-ticker universe of the real audits was not in this grid."]
        cells = [c for c in self._size_cells(ref) if c.planted_ic > 0]
        mde = self.minimum_detectable_ic.get(str(ref))
        if mde is None:
            lines.append(
                f"With {ref} tickers no planted IC in the grid reached "
                f"{_pct(cfg.detection_target)} detection. In this synthetic market a "
                f"NO_EDGE verdict on {ref} tickers does not "
                "rule out an edge of any size tested here."
            )
        else:
            lines.append(
                f"With {ref} tickers, planted IC {_ic(mde)} was the smallest grid edge detected "
                f"in at least {_pct(cfg.detection_target)} of runs. In this synthetic market a "
                f"NO_EDGE verdict on {ref} tickers is evidence against edges of about that size "
                "or larger, and weak evidence about smaller ones."
            )
        if cells:
            lines += ["", f"With {ref} tickers, by planted IC:", ""]
            for c in cells:
                lines.append(
                    f"- {_ic(c.planted_ic)}: EDGE_SURVIVES {c.count(Verdict.EDGE_SURVIVES)}/"
                    f"{c.n_runs}, INCONCLUSIVE {c.count(Verdict.INCONCLUSIVE)}/{c.n_runs}, "
                    f"NO_EDGE {c.count(Verdict.NO_EDGE)}/{c.n_runs}; permutation p <= "
                    f"{t.p_edge} in {c.permutation_passes}/{c.n_runs}"
                )
        others = [n for n in sizes if n != ref]
        if others:
            parts = []
            for n in others:
                value = self.minimum_detectable_ic.get(str(n))
                parts.append(f"{n} tickers: {'not reached' if value is None else _ic(value)}")
            lines += [
                "",
                "The same signal on a larger universe, for comparison (minimum detectable "
                f"planted IC): {'; '.join(parts)}.",
            ]
        lines += [
            "",
            "Caveats: the market is Gaussian with one common factor, the edge is constant "
            "over time and the score carries it without error. Real returns have fat tails "
            "and changing correlations, and real edges come and go, which usually makes an "
            "edge of a given average IC harder to detect than here. Treat the minimum "
            "detectable IC here as optimistic for real data.",
        ]
        return lines
