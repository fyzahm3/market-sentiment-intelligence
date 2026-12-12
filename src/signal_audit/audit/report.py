"""The audit report card and the rules that produce its verdict.

Verdict thresholds live here and nowhere else.
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, model_validator

from signal_audit.audit.metrics import PerformanceSummary


class Verdict(StrEnum):
    LEAK_DETECTED = "LEAK_DETECTED"
    EDGE_SURVIVES = "EDGE_SURVIVES"
    NO_EDGE = "NO_EDGE"
    INCONCLUSIVE = "INCONCLUSIVE"


class Thresholds(BaseModel):
    p_edge: float = 0.05
    p_no_edge: float = 0.20
    deflated_sharpe_edge: float = 0.95
    base_cost_bps: float = 10.0
    stress_cost_bps: float = 25.0


class LeakSummary(BaseModel):
    passed: bool
    cuts_tested: int
    mismatched_cells: int
    first_mismatch_date: dt.date | None = None
    first_mismatch_ticker: str | None = None


class ModelCutoffSummary(BaseModel):
    """Whether the audit period starts after the model's training data ends (PRD A8)."""

    model_id: str
    training_cutoff: dt.date
    cutoff_source: str | None
    audit_start: dt.date
    passed: bool

    @model_validator(mode="after")
    def _passed_matches_dates(self) -> ModelCutoffSummary:
        if self.passed != (self.audit_start > self.training_cutoff):
            raise ValueError("passed must be true exactly when the audit starts after the cutoff")
        return self

    def overlap_reason(self) -> str:
        return (
            f"Audit period overlaps the model's training data (cutoff {self.training_cutoff}, "
            f"audit starts {self.audit_start}); the model may have seen this period."
        )


class AuditReport(BaseModel):
    signal: str
    start: dt.date
    end: dt.date
    n_sessions: int
    top_k: int
    n_trials: int
    leak: LeakSummary
    performance_by_cost_bps: dict[str, PerformanceSummary]
    buy_and_hold: PerformanceSummary
    permutation_p_value: float | None
    n_permutations: int
    deflated_sharpe: float | None
    thresholds: Thresholds
    verdict: Verdict
    reasons: list[str]
    checks_not_run: list[str]
    universe: str | None = None
    data_source: str | None = None
    data_checks: list[str] = []
    model_cutoff: ModelCutoffSummary | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# Audit report: `{self.signal}`",
            "",
            f"**Verdict: {self.verdict.value}**",
            "",
            *[f"- {reason}" for reason in self.reasons],
            "",
            f"Period {self.start} to {self.end} ({self.n_sessions} sessions), "
            f"long-only top {self.top_k}, {self.n_trials} variant(s) tried.",
            "",
        ]
        if self.universe is not None or self.data_source is not None or self.data_checks:
            lines += ["## Data", ""]
            if self.universe is not None:
                lines.append(f"- Universe: {self.universe}")
            if self.data_source is not None:
                lines.append(f"- Source: {self.data_source}")
            lines += [f"- {check}" for check in self.data_checks]
            lines.append("")
        lines += [
            "## Leak check (truncation test)",
            "",
            f"- Result: {'passed' if self.leak.passed else 'FAILED'}",
            f"- Cut dates tested: {self.leak.cuts_tested}",
            f"- Past scores that changed: {self.leak.mismatched_cells}",
        ]
        if self.leak.first_mismatch_date is not None:
            where = f"{self.leak.first_mismatch_date} / {self.leak.first_mismatch_ticker}"
            lines.append(f"- First change: {where}")

        void = "" if self.leak.passed else " (VOID: computed from leaked scores)"
        lines += [
            "",
            f"## Performance{void}",
            "",
            "| Cost (bps) | Total return | CAGR | Sharpe | Sortino | Max drawdown |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for cost, perf in self.performance_by_cost_bps.items():
            lines.append(_row(cost, perf))
        lines.append(_row("buy & hold", self.buy_and_hold))

        lines += ["", "## Statistics", ""]
        if self.permutation_p_value is None:
            lines.append("- Permutation test: not run (leak detected)")
        else:
            lines.append(
                f"- Permutation p-value: {self.permutation_p_value:.4f} "
                f"({self.n_permutations} shuffles, before costs)"
            )
        if self.deflated_sharpe is None:
            lines.append("- Deflated Sharpe: not run (leak detected)")
        else:
            lines.append(
                f"- Deflated Sharpe at {self.thresholds.base_cost_bps:g} bps: "
                f"{self.deflated_sharpe:.4f}"
            )

        if self.model_cutoff is not None:
            c = self.model_cutoff
            lines += [
                "",
                "## Model cutoff check",
                "",
                f"- Result: {'passed' if c.passed else 'FAILED'}",
                f"- Model: {c.model_id}",
                f"- Training data cutoff: {c.training_cutoff}",
                f"- Cutoff source: {c.cutoff_source or 'not stated'}",
                f"- Audit period starts: {c.audit_start}",
            ]
        lines += ["", "## Checks not run", "", *[f"- {item}" for item in self.checks_not_run]]
        t = self.thresholds
        lines += [
            "",
            "## Verdict rules",
            "",
            f"- EDGE_SURVIVES: no leak, p <= {t.p_edge}, deflated Sharpe >= "
            f"{t.deflated_sharpe_edge}, Sharpe at {t.stress_cost_bps:g} bps > 0",
            f"- NO_EDGE: no leak, and p > {t.p_no_edge} or Sharpe at {t.base_cost_bps:g} bps <= 0",
            "- INCONCLUSIVE: anything else",
        ]
        if self.model_cutoff is not None:
            lines.append(
                "- A model-backed signal whose audit period starts on or before the "
                "model's training cutoff is INCONCLUSIVE at best"
            )
        lines += [
            "",
            "_This report evaluates a signal. It is not investment advice._",
            "",
        ]
        return "\n".join(lines)


def _row(label: str, perf: PerformanceSummary) -> str:
    return (
        f"| {label} | {perf.total_return:+.1%} | {perf.cagr:+.1%} | {perf.sharpe:.2f} "
        f"| {perf.sortino:.2f} | {perf.max_drawdown:.1%} |"
    )


def decide_verdict(
    *,
    leak_passed: bool,
    permutation_p_value: float | None,
    deflated_sharpe: float | None,
    sharpe_base_cost: float,
    sharpe_stress_cost: float,
    thresholds: Thresholds,
    model_cutoff: ModelCutoffSummary | None = None,
) -> tuple[Verdict, list[str]]:
    """Pick the verdict.

    When the signal is backed by a model whose training data may cover the
    audit period (``model_cutoff`` failed), an edge could be the model
    remembering what happened, so EDGE_SURVIVES is downgraded to INCONCLUSIVE.
    """
    verdict, reasons = _statistical_verdict(
        leak_passed=leak_passed,
        permutation_p_value=permutation_p_value,
        deflated_sharpe=deflated_sharpe,
        sharpe_base_cost=sharpe_base_cost,
        sharpe_stress_cost=sharpe_stress_cost,
        thresholds=thresholds,
    )
    if verdict is Verdict.LEAK_DETECTED or model_cutoff is None or model_cutoff.passed:
        return verdict, reasons
    if verdict is Verdict.EDGE_SURVIVES:
        verdict = Verdict.INCONCLUSIVE
    return verdict, [model_cutoff.overlap_reason(), *reasons]


def _statistical_verdict(
    *,
    leak_passed: bool,
    permutation_p_value: float | None,
    deflated_sharpe: float | None,
    sharpe_base_cost: float,
    sharpe_stress_cost: float,
    thresholds: Thresholds,
) -> tuple[Verdict, list[str]]:
    if not leak_passed:
        return Verdict.LEAK_DETECTED, [
            "Past scores changed when future data was removed, so the signal uses "
            "information it could not have had. Its performance numbers are void."
        ]
    if permutation_p_value is None or deflated_sharpe is None:
        raise ValueError("statistics are required when no leak was detected")

    t = thresholds
    if sharpe_base_cost <= 0:
        return Verdict.NO_EDGE, [
            f"Sharpe at {t.base_cost_bps:g} bps is {sharpe_base_cost:.2f}, which is not positive."
        ]
    if permutation_p_value > t.p_no_edge:
        return Verdict.NO_EDGE, [
            f"Shuffled scores did as well or better {permutation_p_value:.0%} of the time "
            f"(threshold {t.p_no_edge:.0%})."
        ]
    if (
        permutation_p_value <= t.p_edge
        and deflated_sharpe >= t.deflated_sharpe_edge
        and sharpe_stress_cost > 0
    ):
        return Verdict.EDGE_SURVIVES, [
            "No look-ahead found.",
            f"Beats shuffled scores (p = {permutation_p_value:.4f}).",
            f"Deflated Sharpe {deflated_sharpe:.3f} clears {t.deflated_sharpe_edge}.",
            f"Still positive at {t.stress_cost_bps:g} bps (Sharpe {sharpe_stress_cost:.2f}).",
        ]

    reasons = ["No look-ahead found, but the evidence is not strong enough either way."]
    if permutation_p_value > t.p_edge:
        reasons.append(f"Permutation p = {permutation_p_value:.4f} is above {t.p_edge}.")
    if deflated_sharpe < t.deflated_sharpe_edge:
        reasons.append(f"Deflated Sharpe {deflated_sharpe:.3f} is below {t.deflated_sharpe_edge}.")
    if sharpe_stress_cost <= 0:
        reasons.append(
            f"Sharpe at {t.stress_cost_bps:g} bps is {sharpe_stress_cost:.2f}; "
            "the result does not survive higher costs."
        )
    return Verdict.INCONCLUSIVE, reasons
