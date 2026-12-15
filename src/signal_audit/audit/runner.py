"""Runs every check on a signal and assembles the report card."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from signal_audit.audit.backtest import BacktestConfig, run_backtest
from signal_audit.audit.baselines import buy_and_hold, permutation_test
from signal_audit.audit.cutoff import model_cutoff_check
from signal_audit.audit.leakage import truncation_test
from signal_audit.audit.metrics import PerformanceSummary, deflated_sharpe_ratio, summarize
from signal_audit.audit.report import AuditReport, LeakSummary, Thresholds, decide_verdict
from signal_audit.data.market import MarketData
from signal_audit.data.universe import Survivorship
from signal_audit.signals.base import Signal, align_scores
from signal_audit.signals.examples import honest_signals
from signal_audit.signals.planted import planted_leaks

MODEL_MEMORY_NOT_RUN = "Model memory: whether an LLM behind the signal saw this period in training."
SURVIVORSHIP_NOT_RUN = "Survivorship: whether the ticker universe was chosen with hindsight."
CHECKS_NOT_RUN = [MODEL_MEMORY_NOT_RUN, SURVIVORSHIP_NOT_RUN]
# What the report card says about survivorship when the universe file was read.
SURVIVORSHIP_NOTES: dict[Survivorship, str] = {
    Survivorship.UNKNOWN: (
        "Survivorship bias not controlled: the universe file does not declare how its "
        "tickers were chosen (no '# survivorship:' header), so it may hold only names "
        "that survived to today."
    ),
    Survivorship.CURRENT_CONSTITUENTS: (
        "Survivorship bias not controlled: the universe is declared as current "
        "constituents, so tickers delisted or dropped during the period are missing "
        "and results are biased upward."
    ),
    Survivorship.POINT_IN_TIME: (
        "Survivorship: the universe file declares point-in-time membership. This is "
        "taken on trust and not verified."
    ),
}
ENGAGEMENT_VINTAGE_NOT_RUN = (
    "Engagement vintage: the leak check sees engagement changes only when they are "
    "stored as separate snapshots. Values recorded later but stamped with the posting "
    "time cannot be detected."
)


def checks_not_run(
    data: MarketData,
    *,
    model_cutoff_checked: bool = False,
    survivorship: Survivorship | None = None,
) -> list[str]:
    """Checks the report card cannot vouch for, given the data the audit ran on.

    With ``model_cutoff_checked`` the model-memory item is dropped, because the
    report card carries the model-cutoff check instead. ``survivorship`` is the
    universe file's declaration; when given, the generic survivorship item is
    replaced by what that declaration means for the result.
    """
    items = [i for i in CHECKS_NOT_RUN if not (model_cutoff_checked and i == MODEL_MEMORY_NOT_RUN)]
    if survivorship is not None:
        note = SURVIVORSHIP_NOTES[survivorship]
        items = [note if i == SURVIVORSHIP_NOT_RUN else i for i in items]
    if data.engagement is not None:
        items.append(ENGAGEMENT_VINTAGE_NOT_RUN)
    return items


def audit_signal(
    signal: Signal,
    data: MarketData,
    *,
    top_k: int = 3,
    n_trials: int = 1,
    n_permutations: int = 500,
    seed: int = 0,
    thresholds: Thresholds | None = None,
    universe: str | None = None,
    data_source: str | None = None,
    data_checks: list[str] | None = None,
    survivorship: Survivorship | None = None,
) -> AuditReport:
    """Audit ``signal`` on ``data``.

    ``n_trials`` is the number of variants of this signal that were tried
    before settling on this one. Reporting it honestly is what makes the
    deflated Sharpe ratio meaningful.

    ``universe``, ``data_source`` and ``data_checks`` describe the data and are
    copied onto the report card unchanged. ``survivorship`` is the universe
    file's declaration (see ``data.universe``); it decides what the report card
    says about survivorship bias.
    """
    thresholds = thresholds or Thresholds()
    leak = truncation_test(signal, data)
    scores = align_scores(signal.compute(data), data)

    cost_levels = sorted({0.0, thresholds.base_cost_bps, thresholds.stress_cost_bps})
    results = {
        cost: run_backtest(scores, data, BacktestConfig(top_k=top_k, cost_bps=cost))
        for cost in cost_levels
    }
    performance: dict[str, PerformanceSummary] = {
        f"{cost:g}": summarize(result.returns, result.turnover) for cost, result in results.items()
    }
    base = results[thresholds.base_cost_bps]

    permutation_p: float | None = None
    deflated: float | None = None
    if leak.passed:
        permutation_p = permutation_test(
            scores,
            data,
            BacktestConfig(top_k=top_k),
            rng=np.random.default_rng(seed),
            n_permutations=n_permutations,
        ).p_value
        deflated = deflated_sharpe_ratio(base.returns, n_trials=n_trials)

    start = data.dates[0].date()
    cutoff = model_cutoff_check(signal, start)
    verdict, reasons = decide_verdict(
        leak_passed=leak.passed,
        permutation_p_value=permutation_p,
        deflated_sharpe=deflated,
        sharpe_base_cost=performance[f"{thresholds.base_cost_bps:g}"].sharpe,
        sharpe_stress_cost=performance[f"{thresholds.stress_cost_bps:g}"].sharpe,
        thresholds=thresholds,
        model_cutoff=cutoff,
    )

    first = leak.first_mismatch
    return AuditReport(
        signal=signal.name,
        start=start,
        end=data.dates[-1].date(),
        n_sessions=len(data.dates),
        top_k=top_k,
        n_trials=n_trials,
        leak=LeakSummary(
            passed=leak.passed,
            cuts_tested=len(leak.cuts),
            mismatched_cells=leak.mismatched_cells,
            first_mismatch_date=None if first is None else first[0].date(),
            first_mismatch_ticker=None if first is None else first[1],
        ),
        performance_by_cost_bps=performance,
        buy_and_hold=summarize(buy_and_hold(data)),
        permutation_p_value=permutation_p,
        n_permutations=n_permutations if leak.passed else 0,
        deflated_sharpe=deflated,
        thresholds=thresholds,
        verdict=verdict,
        reasons=reasons,
        checks_not_run=checks_not_run(
            data, model_cutoff_checked=cutoff is not None, survivorship=survivorship
        ),
        universe=universe,
        data_source=data_source,
        data_checks=list(data_checks or []),
        model_cutoff=cutoff,
    )


@dataclass(frozen=True)
class LeakSuiteRow:
    signal: str
    has_leak: bool
    flagged: bool
    mismatched_cells: int

    @property
    def correct(self) -> bool:
        return self.has_leak == self.flagged


@dataclass(frozen=True)
class LeakSuiteSummary:
    leaks: int
    caught: int
    honest: int
    false_alarms: int

    @property
    def passed(self) -> bool:
        return self.caught == self.leaks and self.false_alarms == 0


def summarize_leak_suite(rows: Sequence[LeakSuiteRow]) -> LeakSuiteSummary:
    """Count planted leaks caught and honest signals wrongly flagged."""
    leaks = [r for r in rows if r.has_leak]
    honest = [r for r in rows if not r.has_leak]
    return LeakSuiteSummary(
        leaks=len(leaks),
        caught=sum(r.flagged for r in leaks),
        honest=len(honest),
        false_alarms=sum(r.flagged for r in honest),
    )


def leak_suite_line(summary: LeakSuiteSummary) -> str:
    return (
        f"Planted leaks caught: {summary.caught}/{summary.leaks}. "
        f"Honest signals wrongly flagged: {summary.false_alarms}/{summary.honest}."
    )


def run_leak_suite(data: MarketData) -> list[LeakSuiteRow]:
    """Run the truncation test on signals whose leak status is known."""
    rows = []
    for has_leak, signals in ((False, honest_signals()), (True, planted_leaks())):
        for signal in signals:
            report = truncation_test(signal, data)
            rows.append(
                LeakSuiteRow(
                    signal=signal.name,
                    has_leak=has_leak,
                    flagged=not report.passed,
                    mismatched_cells=report.mismatched_cells,
                )
            )
    return rows
