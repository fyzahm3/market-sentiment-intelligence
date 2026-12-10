from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from typer.testing import CliRunner

from signal_audit import cli
from signal_audit.cli import app
from signal_audit.ledger import Ledger, coverage

UTC = dt.UTC
NOW = dt.datetime(2024, 1, 17, 22, 0, tzinfo=UTC)  # Wednesday, after the close
# Recorded: Jan 8, 9, 12, 16, 17. Jan 10 and 11 were missed; Monday Jan 15 is MLK Day.
RECORDED = [8, 9, 12, 16, 17]


def _ledger(path: Path) -> Ledger:
    book = Ledger(path)
    for day in RECORDED:  # chronological, as the append rules require
        made_at = dt.datetime(2024, 1, day, 22, 0, tzinfo=UTC)
        as_of = dt.date(2024, 1, day)
        book.append("momentum", as_of, {"AAA": 0.5}, made_at=made_at, universe="etfs")
        if day == 16:
            book.append("random", as_of, {"AAA": 0.1}, made_at=made_at, universe="etfs")
    return book


def test_coverage_counts_gaps_and_ignores_holidays(tmp_path: Path) -> None:
    rows = {
        (c.signal, c.universe): c for c in coverage(_ledger(tmp_path / "l.jsonl").entries(), NOW)
    }
    momentum = rows[("momentum", "etfs")]
    assert momentum.first == dt.date(2024, 1, 8)
    assert momentum.last == dt.date(2024, 1, 17)
    assert momentum.sessions == 7  # Jan 15 (holiday) is not a session
    assert momentum.recorded == 5
    assert momentum.missed == (dt.date(2024, 1, 10), dt.date(2024, 1, 11))

    random = rows[("random", "etfs")]
    assert random.first == dt.date(2024, 1, 16)
    assert random.sessions == 2
    assert random.missed == (dt.date(2024, 1, 17),)


def test_coverage_uses_last_completed_session(tmp_path: Path) -> None:
    before_close = dt.datetime(2024, 1, 17, 15, 0, tzinfo=UTC)
    momentum = next(
        c
        for c in coverage(_ledger(tmp_path / "l.jsonl").entries(), before_close)
        if c.signal == "momentum"
    )
    assert momentum.last == dt.date(2024, 1, 16)  # Jan 17 has not closed yet
    assert momentum.sessions == 6
    assert momentum.recorded == 4


def test_coverage_empty() -> None:
    assert coverage([], NOW) == []


def test_verify_prints_coverage_and_exit_code_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_now", lambda: NOW)
    path = tmp_path / "ledger.jsonl"
    _ledger(path)
    result = CliRunner().invoke(app, ["ledger", "verify", str(path)])
    assert result.exit_code == 0, result.output
    assert "Coverage momentum (etfs)" in result.output
    assert "2024-01-10" in result.output
    assert "5/7 sessions recorded" in result.output
    assert "2024-01-15" not in result.output
