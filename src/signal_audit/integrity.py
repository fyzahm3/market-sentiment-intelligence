"""Integrity checks: could a committed result have been hand-edited or produced out of order?

Every check returns a :class:`CheckResult`. The logic reads files under a
repository root and asks git through an injectable ``GitRunner``, so tests can
use a temporary repository. Nothing here writes anything.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from signal_audit.audit.power import PowerStudy
from signal_audit.audit.report import AuditReport, decide_verdict
from signal_audit.ledger import Ledger, LedgerError, OutcomeLog
from signal_audit.sentiment.base import LABELS
from signal_audit.sentiment.eval import FAILED, EvalResult

TOLERANCE = 1e-9
REPORT_LINK = re.compile(r"reports/[\w./-]+\.md")

# Runs ``git <args>`` and returns (exit code, stdout).
GitRunner = Callable[[Sequence[str]], tuple[int, str]]


@dataclass
class CheckResult:
    name: str
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def git_runner(root: Path) -> GitRunner:
    """A ``GitRunner`` that runs git inside ``root``."""

    def run(args: Sequence[str]) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=False
            )
        except FileNotFoundError:
            return 127, ""
        return proc.returncode, proc.stdout

    return run


def _top_level(directory: Path, suffix: str) -> dict[str, Path]:
    if not directory.is_dir():
        return {}
    return {p.stem: p for p in sorted(directory.glob(f"*{suffix}")) if p.is_file()}


def _pairs(directory: Path, result: CheckResult) -> list[tuple[Path, Path]]:
    """(json, md) pairs in ``directory``; unpaired files are problems."""
    jsons, mds = _top_level(directory, ".json"), _top_level(directory, ".md")
    for stem in sorted(set(jsons) ^ set(mds)):
        have, missing = (".json", ".md") if stem in jsons else (".md", ".json")
        result.problems.append(f"{directory.name}/{stem}{have} has no matching {missing}")
    return [(jsons[s], mds[s]) for s in sorted(set(jsons) & set(mds))]


def _same_text(md: Path, rendered: str, result: CheckResult) -> None:
    if md.read_bytes() != rendered.encode("utf-8"):
        result.problems.append(
            f"{md.name}: does not match what its JSON renders to (edited by hand?)"
        )


def _load_reports(reports_dir: Path, result: CheckResult) -> list[tuple[Path, Path, AuditReport]]:
    loaded = []
    for json_path, md_path in _pairs(reports_dir, result):
        try:
            report = AuditReport.model_validate_json(json_path.read_text(encoding="utf-8"))
        except ValidationError as error:
            result.problems.append(f"{json_path.name}: not a valid audit report ({error})")
            continue
        loaded.append((json_path, md_path, report))
    return loaded


def check_report_rendering(reports_dir: Path) -> CheckResult:
    """Each audit report's markdown is exactly what its JSON renders to."""
    result = CheckResult("audit reports re-render")
    for _, md_path, report in _load_reports(reports_dir, result):
        _same_text(md_path, report.to_markdown(), result)
    return result


def check_report_verdicts(reports_dir: Path) -> CheckResult:
    """Each audit report's verdict and reasons recompute from its own stored numbers."""
    result = CheckResult("audit verdicts recompute")
    for json_path, _, report in _load_reports(reports_dir, CheckResult("unused")):
        t = report.thresholds
        perf = report.performance_by_cost_bps
        base_key, stress_key = f"{t.base_cost_bps:g}", f"{t.stress_cost_bps:g}"
        if base_key not in perf or stress_key not in perf:
            result.problems.append(
                f"{json_path.name}: no performance stored at {base_key} or {stress_key} bps"
            )
            continue
        verdict, reasons = decide_verdict(
            leak_passed=report.leak.passed,
            permutation_p_value=report.permutation_p_value,
            deflated_sharpe=report.deflated_sharpe,
            sharpe_base_cost=perf[base_key].sharpe,
            sharpe_stress_cost=perf[stress_key].sharpe,
            thresholds=t,
            model_cutoff=report.model_cutoff,
        )
        if verdict != report.verdict:
            result.problems.append(
                f"{json_path.name}: stored verdict {report.verdict.value} but its own "
                f"numbers give {verdict.value}"
            )
        if reasons != report.reasons:
            result.problems.append(
                f"{json_path.name}: stored reasons differ from the ones its numbers give"
            )
    return result


def _close(name: str, stored: float, expected: float, file: str, result: CheckResult) -> None:
    if abs(stored - expected) > TOLERANCE:
        result.problems.append(
            f"{file}: {name} is {stored} but the confusion matrix gives {expected}"
        )


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _check_eval_numbers(file: str, ev: EvalResult, result: CheckResult) -> None:
    try:
        confusion = {t: {p: ev.confusion[t][p] for p in [*LABELS, FAILED]} for t in LABELS}
    except KeyError as error:
        result.problems.append(f"{file}: confusion matrix is missing {error}")
        return
    total = sum(sum(row.values()) for row in confusion.values())
    if ev.n_docs != total:
        result.problems.append(
            f"{file}: n_docs is {ev.n_docs} but the confusion matrix has {total}"
        )
    if total == 0:
        result.problems.append(f"{file}: empty confusion matrix")
        return
    correct = sum(confusion[label][label] for label in LABELS)
    _close("accuracy", ev.accuracy, correct / total, file, result)

    f1s: list[float] = []
    for label in LABELS:
        tp = confusion[label][label]
        predicted = sum(confusion[t][label] for t in LABELS)
        support = sum(confusion[label].values())
        precision, recall = _div(tp, predicted), _div(tp, support)
        f1 = _div(2 * precision * recall, precision + recall)
        f1s.append(f1)
        stored = ev.per_class.get(label)
        if stored is None:
            result.problems.append(f"{file}: no per-class metrics for {label}")
            continue
        _close(f"{label} precision", stored.precision, precision, file, result)
        _close(f"{label} recall", stored.recall, recall, file, result)
        _close(f"{label} f1", stored.f1, f1, file, result)
        if stored.support != support:
            result.problems.append(f"{file}: {label} support is {stored.support}, matrix {support}")
    _close("macro_f1", ev.macro_f1, sum(f1s) / len(LABELS), file, result)


def check_sentiment_evals(sentiment_dir: Path) -> CheckResult:
    """Each sentiment eval re-renders and its metrics recompute from its confusion matrix."""
    result = CheckResult("sentiment evals")
    for json_path, md_path in _pairs(sentiment_dir, result):
        try:
            ev = EvalResult.model_validate_json(json_path.read_text(encoding="utf-8"))
        except ValidationError as error:
            result.problems.append(f"{json_path.name}: not a valid eval result ({error})")
            continue
        try:
            _same_text(md_path, ev.to_markdown(), result)
        except KeyError as error:
            result.problems.append(f"{json_path.name}: cannot render, missing {error}")
        _check_eval_numbers(json_path.name, ev, result)
    return result


def check_power_studies(power_dir: Path) -> CheckResult:
    """Each power study re-renders, its runs' verdicts and its summaries recompute."""
    result = CheckResult("power studies")
    for json_path, md_path in _pairs(power_dir, result):
        try:
            study = PowerStudy.model_validate_json(json_path.read_text(encoding="utf-8"))
        except ValidationError as error:
            result.problems.append(f"{json_path.name}: not a valid power study ({error})")
            continue
        try:
            recomputed = study.recomputed()
        except (KeyError, ValueError) as error:
            result.problems.append(f"{json_path.name}: cannot recompute ({error!r})")
            continue
        result.problems += [f"{json_path.name}: {p}" for p in study.run_verdict_problems()]
        if recomputed != study:
            result.problems.append(
                f"{json_path.name}: stored counts, rates or means differ from what its "
                "per-run results give"
            )
        try:
            _same_text(md_path, study.to_markdown(), result)
        except KeyError as error:
            result.problems.append(f"{json_path.name}: cannot render, missing {error}")
    return result


def check_chains(records_dir: Path) -> CheckResult:
    """The ledger and outcomes hash chains verify."""
    result = CheckResult("ledger chains")
    ledger_path, outcomes_path = records_dir / "ledger.jsonl", records_dir / "outcomes.jsonl"
    if not ledger_path.exists():
        result.notes.append(f"no {ledger_path.name}; skipped")
        if outcomes_path.exists():
            result.problems.append("outcomes.jsonl exists without a ledger.jsonl")
        return result
    ledger = Ledger(ledger_path)
    try:
        count = ledger.verify()
    except (LedgerError, ValidationError, ValueError) as error:
        result.problems.append(f"ledger.jsonl: {error}")
        return result
    result.notes.append(f"{count} ledger entries verified")
    if not outcomes_path.exists():
        result.notes.append("no outcomes.jsonl; skipped")
        return result
    try:
        scored = OutcomeLog(outcomes_path).verify(ledger.entries())
    except (LedgerError, ValidationError, ValueError) as error:
        result.problems.append(f"outcomes.jsonl: {error}")
        return result
    result.notes.append(f"{scored} outcomes verified")
    return result


def _first_add(git: GitRunner, path: str) -> str | None:
    """Hash of the earliest commit that added ``path``, or None if never committed."""
    code, out = git(["log", "--diff-filter=A", "--format=%H%x20%ct", "--", path])
    if code != 0:
        raise RuntimeError(f"git log failed for {path}")
    lines = [line.split() for line in out.splitlines() if line.strip()]
    if not lines:
        return None
    return min(lines, key=lambda parts: int(parts[1]))[0]


def check_preregistration(root: Path, git: GitRunner) -> CheckResult:
    """A replication design doc was committed strictly before the reports it links."""
    result = CheckResult("pre-registration order")
    docs = sorted((root / "docs" / "replications").glob("*.md"))
    if not docs:
        result.notes.append("no replication docs; skipped")
        return result
    code, out = git(["rev-parse", "--is-shallow-repository"])
    if code != 0:
        result.problems.append("git history unavailable here: fetch full history (fetch-depth: 0)")
        return result
    if out.strip() == "true":
        result.problems.append("git history is shallow: fetch full history (fetch-depth: 0)")
        return result

    for doc in docs:
        doc_rel = doc.relative_to(root).as_posix()
        links = sorted(set(REPORT_LINK.findall(doc.read_text(encoding="utf-8"))))
        try:
            doc_commit = _first_add(git, doc_rel)
        except RuntimeError as error:
            result.problems.append(str(error))
            continue
        for link in links:
            try:
                report_commit = _first_add(git, link)
            except RuntimeError as error:
                result.problems.append(str(error))
                continue
            if report_commit is None:
                result.notes.append(f"{doc.name}: {link} not committed yet")
                continue
            if doc_commit is None:
                result.problems.append(f"{doc_rel} is not committed but {link} is")
                continue
            ancestor, _ = git(["merge-base", "--is-ancestor", doc_commit, report_commit])
            if doc_commit == report_commit or ancestor != 0:
                result.problems.append(
                    f"{link} was not added strictly after its design {doc_rel} "
                    f"(design {doc_commit[:8]}, report {report_commit[:8]})"
                )
            else:
                result.notes.append(f"{doc.name} precedes {link}")
    return result


def run_integrity(root: Path, git: GitRunner | None = None) -> list[CheckResult]:
    """Run all six checks against the repository at ``root``."""
    runner = git or git_runner(root)
    return [
        check_report_rendering(root / "reports"),
        check_report_verdicts(root / "reports"),
        check_sentiment_evals(root / "reports" / "sentiment"),
        check_power_studies(root / "reports" / "power"),
        check_chains(root / "records"),
        check_preregistration(root, runner),
    ]
