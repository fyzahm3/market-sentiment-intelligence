from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from signal_audit.audit.runner import LeakSuiteRow, leak_suite_line, summarize_leak_suite
from signal_audit.cli import app
from signal_audit.site.build import load_reports
from signal_audit.site.readme import (
    END_MARKER,
    START_MARKER,
    ReadmeMarkerError,
    render_results_block,
    replace_results_block,
)
from signal_audit.site.render import ReportInput
from tests.test_site import _report, _write_report

REPO_ROOT = Path(__file__).resolve().parent.parent
ROWS = [
    LeakSuiteRow("honest_a", False, False, 0),
    LeakSuiteRow("honest_b", False, True, 3),
    LeakSuiteRow("leak_a", True, True, 5),
    LeakSuiteRow("leak_b", True, False, 0),
    LeakSuiteRow("leak_c", True, True, 9),
]
runner = CliRunner()


def _readme(tmp_path: Path, inner: str = "") -> Path:
    path = tmp_path / "README.md"
    path.write_text(f"before\n\n{START_MARKER}\n{inner}{END_MARKER}\n\nafter\n", encoding="utf-8")
    return path


def test_row_formatting_and_sorted_cost_columns() -> None:
    block = render_results_block([ReportInput("momentum_us_etfs", _report(), True)], ROWS)
    lines = block.splitlines()
    header = next(ln for ln in lines if ln.startswith("| Signal | Universe"))
    assert header.index("Sharpe at 0 bps") < header.index("Sharpe at 10 bps")
    assert header.index("Sharpe at 10 bps") < header.index("Sharpe at 25 bps")
    row = next(ln for ln in lines if ln.startswith("| momentum |"))
    assert row == (
        "| momentum | us_etfs | 2020-01-02 to 2023-12-29 | `NO_EDGE` | 0.123 | 0.50 "
        "| 0.46 | 0.10 | -0.50 | 0.77 | [report](reports/momentum_us_etfs.md) |"
    )


def test_no_reports_message() -> None:
    assert "No audit reports yet." in render_results_block([], ROWS)


def test_leak_summary_matches_hand_built_rows() -> None:
    summary = summarize_leak_suite(ROWS)
    assert (summary.leaks, summary.caught, summary.honest, summary.false_alarms) == (3, 2, 2, 1)
    assert not summary.passed
    expected = "Planted leaks caught: 2/3. Honest signals wrongly flagged: 1/2."
    assert leak_suite_line(summary) == expected
    block = render_results_block([], ROWS)
    assert expected in block
    assert "| `leak_b` | planted leak | no |" in block
    assert "| `honest_b` | honest | yes |" in block


def test_subdirectory_reports_ignored(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _write_report(reports, "momentum_x", _report())
    (reports / "sentiment").mkdir()
    (reports / "sentiment" / "eval.json").write_text('{"not": "an audit report"}')
    assert [i.stem for i in load_reports(reports)] == ["momentum_x"]


def test_only_block_changes_even_when_empty_initially() -> None:
    text = f"before\n\n{START_MARKER}\n{END_MARKER}\n\nafter\n"
    new = replace_results_block(text, "BLOCK")
    assert new == f"before\n\n{START_MARKER}\nBLOCK\n{END_MARKER}\n\nafter\n"
    again = replace_results_block(new, "BLOCK2\nmore")
    assert again.startswith(f"before\n\n{START_MARKER}\n")
    assert again.endswith(f"\n{END_MARKER}\n\nafter\n")
    assert "BLOCK\n" not in again


@pytest.mark.parametrize(
    "text",
    ["no markers\n", f"{START_MARKER}\nonly start\n", f"{END_MARKER}\n{START_MARKER}\n"],
)
def test_missing_markers_raise(text: str) -> None:
    with pytest.raises(ReadmeMarkerError):
        replace_results_block(text, "x")


def test_deterministic() -> None:
    items = [ReportInput("b", _report("b"), False), ReportInput("a", _report("a"), True)]
    assert render_results_block(items, ROWS) == render_results_block(items[::-1], ROWS)


def test_cli_write_then_check(tmp_path: Path) -> None:
    readme = _readme(tmp_path, "stale\n")
    reports = tmp_path / "reports"
    _write_report(reports, "momentum_x", _report())
    args = ["readme", "--readme", str(readme), "--reports", str(reports)]

    stale = runner.invoke(app, [*args, "--check"])
    assert stale.exit_code == 1
    assert "out of date" in stale.output
    assert "stale" in readme.read_text(encoding="utf-8")  # --check wrote nothing

    assert runner.invoke(app, args).exit_code == 0
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("before\n\n") and text.endswith("\n\nafter\n")
    assert "`NO_EDGE`" in text

    assert runner.invoke(app, [*args, "--check"]).exit_code == 0


def test_cli_missing_markers_fails(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("nothing here\n", encoding="utf-8")
    result = runner.invoke(
        app, ["readme", "--readme", str(readme), "--reports", str(tmp_path / "r")]
    )
    assert result.exit_code == 1
    assert "results:start" in result.output


def test_repo_readme_is_up_to_date() -> None:
    result = runner.invoke(
        app,
        [
            "readme",
            "--check",
            "--readme",
            str(REPO_ROOT / "README.md"),
            "--reports",
            str(REPO_ROOT / "reports"),
        ],
    )
    assert result.exit_code == 0, result.output
