"""Build the static site: load committed files, render, write, copy raw inputs."""

from __future__ import annotations

import datetime as dt
import shutil
from dataclasses import dataclass
from pathlib import Path

from signal_audit.audit.report import AuditReport
from signal_audit.ledger import Ledger, LedgerError, OutcomeLog, coverage
from signal_audit.site.render import (
    BuildInfo,
    ReportInput,
    SiteData,
    Verification,
    render_site,
)

# Written into every built site. The build only deletes an existing output
# directory that carries this marker, so a mistyped --out cannot wipe the repo.
SITE_MARKER = ".sigaudit-site"


def _clear_output(out: Path) -> None:
    if not out.exists():
        return
    if not out.is_dir():
        raise FileExistsError(f"{out} exists and is not a directory")
    if any(out.iterdir()) and not (out / SITE_MARKER).is_file():
        raise FileExistsError(
            f"{out} is not empty and was not built by `sigaudit site build` "
            f"(no {SITE_MARKER} file); refusing to delete it"
        )
    shutil.rmtree(out)


@dataclass(frozen=True)
class BuildResult:
    files: list[str]
    ledger_verification: Verification
    outcomes_verification: Verification

    @property
    def verified(self) -> bool:
        return self.ledger_verification.ok and self.outcomes_verification.ok


def load_reports(reports_dir: Path) -> list[ReportInput]:
    """Parse every ``*.json`` report. A malformed file raises."""
    if not reports_dir.is_dir():
        return []
    items = []
    for path in sorted(reports_dir.glob("*.json")):
        report = AuditReport.model_validate_json(path.read_text(encoding="utf-8"))
        items.append(ReportInput(path.stem, report, path.with_suffix(".md").exists()))
    return items


def build_site(
    *,
    out: Path,
    reports_dir: Path,
    records_dir: Path,
    now: dt.datetime,
    repo_url: str,
    source_commit: str | None = None,
) -> BuildResult:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    ledger_path = records_dir / "ledger.jsonl"
    outcomes_path = records_dir / "outcomes.jsonl"
    ledger, log = Ledger(ledger_path), OutcomeLog(outcomes_path)

    reports = load_reports(reports_dir)
    entries = ledger.entries()
    outcomes = log.records()

    try:
        ledger_result = Verification(True, ledger.verify())
    except LedgerError as error:
        ledger_result = Verification(False, message=str(error))
    try:
        outcomes_result = Verification(True, log.verify(entries))
    except LedgerError as error:
        outcomes_result = Verification(False, message=str(error))

    copies: list[tuple[Path, str]] = []
    for item in reports:
        copies.append((reports_dir / f"{item.stem}.json", f"{item.stem}.json"))
        if item.has_markdown:
            copies.append((reports_dir / f"{item.stem}.md", f"{item.stem}.md"))
    for path in (ledger_path, outcomes_path):
        if path.exists():
            copies.append((path, path.name))

    data = SiteData(
        reports=reports,
        entries=entries,
        outcomes=outcomes,
        coverage=coverage(entries, now),
        ledger_verification=ledger_result,
        outcomes_verification=outcomes_result,
        data_files=[name for _, name in copies],
        ledger_present=ledger_path.exists(),
        outcomes_present=outcomes_path.exists(),
    )
    files = render_site(data, BuildInfo(now=now, repo_url=repo_url, source_commit=source_commit))

    _clear_output(out)
    out.mkdir(parents=True)
    (out / SITE_MARKER).write_text("Built by `sigaudit site build`.\n", encoding="utf-8")
    for rel, content in files.items():
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    (out / "data").mkdir(parents=True, exist_ok=True)
    for source, name in sorted(copies, key=lambda c: c[1]):
        shutil.copyfile(source, out / "data" / name)

    return BuildResult(sorted(files), ledger_result, outcomes_result)
