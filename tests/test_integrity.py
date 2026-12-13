from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from signal_audit.audit.report import AuditReport, decide_verdict
from signal_audit.cli import app
from signal_audit.integrity import (
    CheckResult,
    check_chains,
    check_preregistration,
    check_report_rendering,
    check_report_verdicts,
    check_sentiment_evals,
    git_runner,
)
from signal_audit.sentiment.base import Prediction
from signal_audit.sentiment.eval import evaluate
from tests.test_ledger import _filled
from tests.test_site import _report, _write_report


def _consistent_report() -> AuditReport:
    report = _report()
    perf = report.performance_by_cost_bps
    verdict, reasons = decide_verdict(
        leak_passed=report.leak.passed,
        permutation_p_value=report.permutation_p_value,
        deflated_sharpe=report.deflated_sharpe,
        sharpe_base_cost=perf["10"].sharpe,
        sharpe_stress_cost=perf["25"].sharpe,
        thresholds=report.thresholds,
    )
    return report.model_copy(update={"verdict": verdict, "reasons": reasons})


runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]


def _mentions(result: CheckResult, text: str) -> bool:
    return any(text in problem for problem in result.problems)


# --- audit reports ---------------------------------------------------------


def test_report_rendering_passes_and_catches_edited_number(tmp_path: Path) -> None:
    _write_report(tmp_path, "r", _report())
    assert check_report_rendering(tmp_path).passed
    md = tmp_path / "r.md"
    md.write_text(md.read_text(encoding="utf-8").replace("0.46", "0.99"), encoding="utf-8")
    result = check_report_rendering(tmp_path)
    assert not result.passed
    assert _mentions(result, "r.md")


def test_report_unpaired_files_fail(tmp_path: Path) -> None:
    _write_report(tmp_path, "r", _report())
    (tmp_path / "r.json").unlink()
    assert _mentions(check_report_rendering(tmp_path), "no matching .json")
    _write_report(tmp_path, "s", _report())
    (tmp_path / "s.md").unlink()
    assert _mentions(check_report_rendering(tmp_path), "no matching .md")


def test_report_verdict_passes_and_catches_tampering(tmp_path: Path) -> None:
    _write_report(tmp_path, "r", _consistent_report())
    assert check_report_verdicts(tmp_path).passed
    path = tmp_path / "r.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    real = data["verdict"]
    data["verdict"] = "EDGE_SURVIVES"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _mentions(check_report_verdicts(tmp_path), "stored verdict")

    data["verdict"] = real
    data["reasons"] = ["something kinder"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _mentions(check_report_verdicts(tmp_path), "reasons")


# --- sentiment evals -------------------------------------------------------


def _write_eval(directory: Path) -> Path:
    gold = ["positive", "negative", "neutral", "neutral", "positive"]
    preds = ["positive", "negative", "neutral", "positive", "neutral"]
    results = [Prediction(label=p, score=0.9) for p in preds]  # type: ignore[arg-type]
    ev = evaluate(
        gold,  # type: ignore[arg-type]
        results,
        model_name="fixture",
        model_id="fixture-1",
        labelled_set="tiny",
        elapsed_seconds=1.0,
        cost_usd=0.0,
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "e.json").write_text(ev.model_dump_json(indent=2), encoding="utf-8")
    (directory / "e.md").write_text(ev.to_markdown(), encoding="utf-8")
    return directory / "e.json"


def test_sentiment_eval_passes_and_catches_tampering(tmp_path: Path) -> None:
    path = _write_eval(tmp_path)
    assert check_sentiment_evals(tmp_path).passed

    data = json.loads(path.read_text(encoding="utf-8"))
    data["accuracy"] = 0.99
    path.write_text(json.dumps(data), encoding="utf-8")
    result = check_sentiment_evals(tmp_path)
    assert _mentions(result, "accuracy")
    assert _mentions(result, "e.md")  # the markdown no longer matches either

    _write_eval(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["n_docs"] = 6
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _mentions(check_sentiment_evals(tmp_path), "n_docs")

    _write_eval(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["per_class"]["positive"]["f1"] = 0.99
    data["macro_f1"] = 0.99
    path.write_text(json.dumps(data), encoding="utf-8")
    result = check_sentiment_evals(tmp_path)
    assert _mentions(result, "positive f1")
    assert _mentions(result, "macro_f1")


def test_sentiment_edited_markdown_fails(tmp_path: Path) -> None:
    _write_eval(tmp_path)
    md = tmp_path / "e.md"
    md.write_text(md.read_text(encoding="utf-8").replace("0.6000", "0.9000"), encoding="utf-8")
    assert _mentions(check_sentiment_evals(tmp_path), "e.md")


# --- chains ----------------------------------------------------------------


def test_chains_pass_and_catch_corruption(tmp_path: Path) -> None:
    _filled(tmp_path / "ledger.jsonl")
    assert check_chains(tmp_path).passed

    path = tmp_path / "ledger.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("0.5", "0.9", 1), encoding="utf-8")
    result = check_chains(tmp_path)
    assert not result.passed
    assert _mentions(result, "hash")


def test_chains_skip_when_absent(tmp_path: Path) -> None:
    result = check_chains(tmp_path)
    assert result.passed
    assert result.notes


# --- pre-registration ------------------------------------------------------


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def _repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    (root / "docs" / "replications").mkdir(parents=True)
    (root / "reports").mkdir()
    return root


def _commit(root: Path, message: str, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)


DOC = "docs/replications/d.md"
REPORT = "reports/r.md"
DOC_TEXT = "Result: [r](../../reports/r.md)\n"


def test_prereg_passes_when_design_first(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo")
    _commit(root, "design", {DOC: DOC_TEXT})
    _commit(root, "result", {REPORT: "x"})
    result = check_preregistration(root, git_runner(root))
    assert result.passed, result.problems


def test_prereg_fails_when_same_commit(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo")
    _commit(root, "both", {DOC: DOC_TEXT, REPORT: "x"})
    result = check_preregistration(root, git_runner(root))
    assert _mentions(result, "strictly after")


def test_prereg_fails_when_report_first(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo")
    _commit(root, "result", {REPORT: "x"})
    _commit(root, "design", {DOC: DOC_TEXT})
    assert _mentions(check_preregistration(root, git_runner(root)), "strictly after")


def test_prereg_uncommitted_report_is_fine(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo")
    _commit(root, "design", {DOC: DOC_TEXT})
    result = check_preregistration(root, git_runner(root))
    assert result.passed
    assert any("not committed yet" in note for note in result.notes)


def test_prereg_fails_on_shallow_history(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo")
    _commit(root, "design", {DOC: DOC_TEXT})

    def shallow(args: object) -> tuple[int, str]:
        return 0, "true\n"

    result = check_preregistration(root, shallow)  # type: ignore[arg-type]
    assert _mentions(result, "fetch full history")


def test_prereg_fails_when_git_unavailable(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo")
    _commit(root, "design", {DOC: DOC_TEXT})
    result = check_preregistration(root, lambda args: (128, ""))
    assert _mentions(result, "fetch full history")


# --- command ---------------------------------------------------------------


def test_command_fails_on_tampered_tree(tmp_path: Path) -> None:
    _write_report(tmp_path / "reports", "r", _report())
    md = tmp_path / "reports" / "r.md"
    md.write_text(md.read_text(encoding="utf-8").replace("0.46", "0.99"), encoding="utf-8")
    result = runner.invoke(app, ["integrity", "--root", str(tmp_path)])
    assert result.exit_code == 1
    assert "FAIL" in result.output


@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="needs the git checkout")
def test_command_passes_on_real_repo() -> None:
    result = runner.invoke(app, ["integrity", "--root", str(REPO_ROOT)])
    assert result.exit_code == 0, result.output
    assert "All 5 checks passed" in result.output
