from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from signal_audit.audit.metrics import PerformanceSummary
from signal_audit.audit.report import (
    AuditReport,
    LeakSummary,
    ModelCutoffSummary,
    Thresholds,
    Verdict,
)
from signal_audit.cli import app
from signal_audit.ledger import Ledger, Outcome
from signal_audit.ledger.ledger import GENESIS_HASH
from signal_audit.ledger.outcomes import OUTCOME_COST_BPS, _digest, _hashed_content
from signal_audit.site.build import SITE_MARKER, build_site
from signal_audit.site.render import compounded_return, fmt_pct, top_picks

UTC = dt.UTC
NOW = dt.datetime(2024, 1, 12, 6, 0, tzinfo=UTC)
REPO = "https://example.test/repo"


def _perf(sharpe: float) -> PerformanceSummary:
    return PerformanceSummary(
        total_return=0.1234,
        cagr=0.05,
        annual_volatility=0.2,
        sharpe=sharpe,
        sortino=0.4,
        max_drawdown=-0.3,
        mean_daily_turnover=0.25,
    )


def _report(signal: str = "momentum", universe: str | None = "us_etfs:abc") -> AuditReport:
    return AuditReport(
        signal=signal,
        start=dt.date(2020, 1, 2),
        end=dt.date(2023, 12, 29),
        n_sessions=1000,
        top_k=3,
        n_trials=1,
        leak=LeakSummary(passed=True, cuts_tested=5, mismatched_cells=0),
        performance_by_cost_bps={"25": _perf(-0.5), "0": _perf(0.4567), "10": _perf(0.1)},
        buy_and_hold=_perf(0.77),
        permutation_p_value=0.12345,
        n_permutations=500,
        deflated_sharpe=0.5,
        thresholds=Thresholds(),
        verdict=Verdict.NO_EDGE,
        reasons=["because"],
        checks_not_run=["a check"],
        universe=universe,
        data_source="synthetic",
        data_checks=["ok"],
    )


def _write_report(directory: Path, stem: str, report: AuditReport) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (directory / f"{stem}.md").write_text(report.to_markdown(), encoding="utf-8")


def _ledger(records: Path) -> Ledger:
    ledger = Ledger(records / "ledger.jsonl")
    scores = {"AAA": 0.1, "BBB": 0.5, "CCC": 0.5, "DDD": -1.0}
    for day in (8, 9):
        ledger.append(
            "momentum",
            dt.date(2024, 1, day),
            scores,
            made_at=dt.datetime(2024, 1, day, 22, 0, tzinfo=UTC),
            universe="us_etfs",
            top_k=2,
        )
    # 2024-01-10 is skipped on purpose; 2024-01-11 is recorded.
    ledger.append(
        "momentum",
        dt.date(2024, 1, 11),
        scores,
        made_at=dt.datetime(2024, 1, 11, 22, 0, tzinfo=UTC),
        universe="us_etfs",
        top_k=2,
    )
    return ledger


def _add_outcomes(records: Path, ledger: Ledger, net_returns: list[float]) -> None:
    entries = ledger.entries()
    prev = GENESIS_HASH
    lines = []
    for seq, net in enumerate(net_returns):
        entry = entries[seq]
        entered = dt.date(2024, 1, 9 + seq)
        exited = dt.date(2024, 1, 10 + seq)
        fields: dict[str, object] = {
            "seq": seq,
            "made_at": dt.datetime(2024, 1, 11 + seq, 22, 0, tzinfo=UTC),
            "entry_seq": entry.seq,
            "entry_hash": entry.hash,
            "signal": entry.signal,
            "universe": entry.universe,
            "as_of": entry.as_of,
            "top_k": 2,
            "entered": entered,
            "exited": exited,
            "weights": {"BBB": 0.5, "CCC": 0.5},
            "ticker_returns": {"BBB": 0.01, "CCC": 0.02},
            "gross_return": net + 0.001,
            "turnover": 1.0,
            "cost_bps": OUTCOME_COST_BPS,
            "net_return": net,
            "price_source": "test",
            "prev_hash": prev,
            "hash": "",
        }
        draft = Outcome.model_validate(fields)
        done = draft.model_copy(update={"hash": _digest(_hashed_content(draft))})
        lines.append(done.model_dump_json())
        prev = done.hash
    (records / "outcomes.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build(tmp_path: Path, name: str = "_site", now: dt.datetime = NOW) -> Path:
    out = tmp_path / name
    build_site(
        out=out,
        reports_dir=tmp_path / "reports",
        records_dir=tmp_path / "records",
        now=now,
        repo_url=REPO,
        source_commit="abcdef1234567890",
    )
    return out


@pytest.fixture
def populated(tmp_path: Path) -> Path:
    _write_report(tmp_path / "reports", "momentum_us_etfs", _report())
    records = tmp_path / "records"
    ledger = _ledger(records)
    _add_outcomes(records, ledger, [0.01, -0.02])
    return tmp_path


def test_leaderboard_row(populated: Path) -> None:
    html = (_build(populated) / "index.html").read_text(encoding="utf-8")
    assert "NO_EDGE" in html
    assert "us_etfs" in html and "us_etfs:abc" not in html
    assert "0.123" in html  # p-value, 3 decimals
    assert "0.50" in html  # deflated Sharpe
    assert "0.46" in html  # Sharpe at 0 bps
    assert "0.77" in html  # buy-and-hold Sharpe
    assert "2020-01-02 to 2023-12-29" in html
    assert "reports/momentum_us_etfs.html" in html
    assert "Evaluates signals. Not investment advice." in html
    assert f"{REPO}/commit/abcdef1234567890" in html
    assert "hash chain verified OK" in html
    # cost columns sorted by bps: 0, 10, 25
    assert html.index("Sharpe at 0 bps") < html.index("Sharpe at 10 bps")
    assert html.index("Sharpe at 10 bps") < html.index("Sharpe at 25 bps")


def test_report_page(populated: Path) -> None:
    out = _build(populated)
    html = (out / "reports" / "momentum_us_etfs.html").read_text(encoding="utf-8")
    assert "12.34%" in html and "because" in html and "a check" in html
    assert "../data/momentum_us_etfs.json" in html
    assert (out / "data" / "momentum_us_etfs.md").exists()


def test_report_page_shows_the_model_cutoff_check(tmp_path: Path) -> None:
    cutoff = ModelCutoffSummary(
        model_id="claude-haiku-5-5",
        training_cutoff=dt.date(2026, 6, 30),
        cutoff_source="model card <source>",
        audit_start=dt.date(2020, 1, 2),
        passed=False,
    )
    _write_report(
        tmp_path / "reports", "llm", _report().model_copy(update={"model_cutoff": cutoff})
    )
    _write_report(tmp_path / "reports", "plain", _report())
    out = _build(tmp_path)
    html = (out / "reports" / "llm.html").read_text(encoding="utf-8")
    assert "Model cutoff check: <strong>failed</strong>" in html
    assert "claude-haiku-5-5" in html and "2026-06-30" in html
    assert "model card &lt;source&gt;" in html
    plain = (out / "reports" / "plain.html").read_text(encoding="utf-8")
    assert "Model cutoff check" not in plain

    passed = cutoff.model_copy(update={"audit_start": dt.date(2026, 7, 1), "passed": True})
    _write_report(
        tmp_path / "reports", "llm", _report().model_copy(update={"model_cutoff": passed})
    )
    html = (_build(tmp_path) / "reports" / "llm.html").read_text(encoding="utf-8")
    assert "Model cutoff check: passed" in html


def test_html_is_escaped(tmp_path: Path) -> None:
    evil = "<script>alert(1)</script>"
    _write_report(tmp_path / "reports", "evil", _report(signal=evil, universe=f"{evil}:x"))
    out = _build(tmp_path)
    for page in ("index.html", "reports/evil.html"):
        html = (out / page).read_text(encoding="utf-8")
        assert "<script>" not in html
        assert "&lt;script&gt;" in html


def test_tampered_ledger_shows_failed(populated: Path) -> None:
    path = populated / "records" / "ledger.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["scores"]["AAA"] = 99.0
    lines[0] = json.dumps(first)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = _build(populated)
    for page in ("index.html", "ledger.html"):
        html = (out / page).read_text(encoding="utf-8")
        assert "verification FAILED" in html
        assert "do not match its hash" in html
        assert "Ledger: hash chain verified OK" not in html


def test_empty_records_state(tmp_path: Path) -> None:
    out = _build(tmp_path)
    index = (out / "index.html").read_text(encoding="utf-8")
    ledger = (out / "ledger.html").read_text(encoding="utf-8")
    assert "No audit reports yet" in index
    assert "none yet" in index
    assert "No ledger entries yet" in ledger
    assert "verified OK" not in index


def test_malformed_report_raises(tmp_path: Path) -> None:
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        _build(tmp_path)


def test_deterministic(populated: Path) -> None:
    a, b = _build(populated, "a"), _build(populated, "b")
    names_a = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    names_b = sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    assert names_a == names_b
    for name in names_a:
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_ledger_page_missed_dates_and_picks(populated: Path) -> None:
    html = (_build(populated) / "ledger.html").read_text(encoding="utf-8")
    assert "2024-01-10" in html  # the skipped session
    assert "BBB (0.5000), CCC (0.5000)" in html  # top 2, ties by ticker
    assert "AAA (0.1000)" not in html
    assert "uv run sigaudit ledger verify" in html
    assert "3 / 4" in html


def test_compounded_forward_return(populated: Path) -> None:
    assert compounded_return([0.01, -0.02]) == pytest.approx(1.01 * 0.98 - 1)
    assert compounded_return([]) is None
    assert fmt_pct(None) == "—"
    html = (_build(populated) / "index.html").read_text(encoding="utf-8")
    assert fmt_pct(1.01 * 0.98 - 1) in html  # -0.98%
    assert fmt_pct(-0.005) in html  # mean net return
    assert "Forward results carry no verdict." in html


def test_top_picks_without_top_k(populated: Path) -> None:
    entry = Ledger(populated / "records" / "ledger.jsonl").entries()[0]
    assert [t for t, _ in top_picks(entry)] == ["BBB", "CCC"]
    assert [t for t, _ in top_picks(entry.model_copy(update={"top_k": None}))] == [
        "BBB",
        "CCC",
        "AAA",
        "DDD",
    ]


def test_cli_site_build(populated: Path) -> None:
    out = populated / "cli_site"
    result = CliRunner().invoke(
        app,
        [
            "site",
            "build",
            "--out",
            str(out),
            "--reports",
            str(populated / "reports"),
            "--records",
            str(populated / "records"),
            "--now",
            "2024-01-12T06:00:00+00:00",
        ],
    )
    assert result.exit_code == 0, result.output
    for name in ("index.html", "ledger.html", "data/ledger.jsonl", "data/outcomes.jsonl"):
        assert (out / name).exists()


def test_cli_tampered_exits_zero_with_warning(populated: Path) -> None:
    path = populated / "records" / "ledger.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("0.5", "0.6", 1), encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "site",
            "build",
            "--out",
            str(populated / "s"),
            "--reports",
            str(populated / "reports"),
            "--records",
            str(populated / "records"),
        ],
    )
    assert result.exit_code == 0
    assert "FAILED" in result.output


def test_build_refuses_to_delete_a_directory_it_did_not_build(tmp_path: Path) -> None:

    out = tmp_path / "precious"
    out.mkdir()
    (out / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing to delete"):
        build_site(
            out=out,
            reports_dir=tmp_path / "no-reports",
            records_dir=tmp_path / "no-records",
            now=dt.datetime(2026, 12, 12, 6, tzinfo=dt.UTC),
            repo_url="https://example.invalid/repo",
        )
    assert (out / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_build_replaces_its_own_previous_output(tmp_path: Path) -> None:

    out = tmp_path / "_site"
    kwargs = dict(
        out=out,
        reports_dir=tmp_path / "no-reports",
        records_dir=tmp_path / "no-records",
        now=dt.datetime(2026, 12, 12, 6, tzinfo=dt.UTC),
        repo_url="https://example.invalid/repo",
    )
    build_site(**kwargs)  # type: ignore[arg-type]
    (out / "stale.html").write_text("old", encoding="utf-8")
    build_site(**kwargs)  # type: ignore[arg-type]
    assert (out / SITE_MARKER).is_file()
    assert not (out / "stale.html").exists()
    assert (out / "index.html").is_file()
