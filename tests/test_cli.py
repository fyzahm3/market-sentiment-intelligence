from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from signal_audit import __version__, cli
from signal_audit.audit.backtest import BacktestConfig, run_backtest
from signal_audit.cli import app
from signal_audit.config import get_settings
from signal_audit.data.adapters.prices import PriceSource, prices_sha256
from signal_audit.data.market import MarketData
from signal_audit.data.synthetic import DEFAULT_TICKERS, synthetic_market
from signal_audit.ledger import Ledger, OutcomeLog
from signal_audit.ledger.outcomes import holding_window
from signal_audit.sessions import session_close_utc
from signal_audit.signals.examples import MomentumSignal, honest_signals
from signal_audit.signals.planted import planted_leaks
from tests.conftest import session_prices

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_leak_suite_passes() -> None:
    result = runner.invoke(app, ["leak-suite"])
    assert result.exit_code == 0, result.output
    n_leaks, n_honest = len(planted_leaks()), len(honest_signals())
    assert f"Planted leaks caught: {n_leaks}/{n_leaks}" in result.output
    assert f"wrongly flagged: 0/{n_honest}" in result.output


def test_demo_writes_report_cards(tmp_path: Path) -> None:
    result = runner.invoke(app, ["demo", "--permutations", "20", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "mention_spike.md").exists()
    assert (tmp_path / "leak_future_return.json").exists()


def test_ledger_verify(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    Ledger(path).append(
        "momentum",
        dt.date(2024, 1, 8),
        {"AAA": 0.5},
        made_at=dt.datetime(2024, 1, 8, 22, 0, tzinfo=dt.UTC),
    )
    ok = runner.invoke(app, ["ledger", "verify", str(path)])
    assert ok.exit_code == 0
    assert "1 entries verified" in ok.output

    path.write_text(path.read_text(encoding="utf-8").replace("0.5", "0.9"), encoding="utf-8")
    broken = runner.invoke(app, ["ledger", "verify", str(path)])
    assert broken.exit_code == 1


def test_ledger_verify_missing_file(tmp_path: Path) -> None:
    result = runner.invoke(app, ["ledger", "verify", str(tmp_path / "none.jsonl")])
    assert result.exit_code == 1


class FakeLoader:
    """Stands in for ``load_prices_cached``: synthetic prices, no network."""

    def __init__(self, data: MarketData) -> None:
        self.data = data
        self.calls: list[tuple[list[str], str, str, bool]] = []

    def __call__(
        self,
        tickers: Sequence[str],
        start: str,
        end: str,
        cache_dir: Path,
        *,
        refresh: bool = False,
    ) -> tuple[MarketData, PriceSource]:
        self.calls.append((list(tickers), start, end, refresh))
        source = PriceSource(
            provider="fake",
            provider_version="0.0",
            adjusted=True,
            downloaded_at=dt.datetime(2026, 11, 17, 12, 0, tzinfo=dt.UTC),
            sha256=prices_sha256(self.data),
            cache_file=cache_dir / "prices_fake.parquet",
        )
        return self.data, source


def _prices_only(n_days: int = 300) -> MarketData:
    market = synthetic_market(n_days=n_days, seed=5)
    return MarketData(opens=market.opens, closes=market.closes)


@pytest.fixture
def universe_file(tmp_path: Path) -> Path:
    path = tmp_path / "test_universe.txt"
    path.write_text("# synthetic\n" + "\n".join(DEFAULT_TICKERS) + "\n", encoding="utf-8")
    return path


def _audit_args(universe: Path, *extra: str) -> list[str]:
    return [
        "audit",
        "--universe",
        str(universe),
        "--start",
        "2021-01-01",
        "--end",
        "2022-01-01",
        "--permutations",
        "20",
        *extra,
    ]


def test_audit_writes_report_card(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = FakeLoader(_prices_only())
    monkeypatch.setattr(cli, "load_prices_cached", loader)
    out = tmp_path / "reports"
    result = runner.invoke(
        app, _audit_args(universe_file, "--signal", "momentum", "--out", str(out), "--refresh")
    )
    assert result.exit_code == 0, result.output
    assert loader.calls == [(list(DEFAULT_TICKERS), "2021-01-01", "2022-01-01", True)]

    md = out / "momentum_test_universe.md"
    js = out / "momentum_test_universe.json"
    assert md.exists() and js.exists()
    markdown = md.read_text(encoding="utf-8")
    assert "## Data" in markdown
    assert "- Universe: test_universe: AAA, BBB" in markdown
    assert "- Source: fake 0.0, split/dividend adjusted" in markdown
    assert "- Non-positive prices: 0" in markdown
    assert "Market holidays" not in markdown
    assert "Data checks:" in result.output


def test_audit_rejects_unknown_signal(universe_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loader = FakeLoader(_prices_only())
    monkeypatch.setattr(cli, "load_prices_cached", loader)
    for name in ("nonsense", "mention_spike"):
        result = runner.invoke(app, _audit_args(universe_file, "--signal", name))
        assert result.exit_code == 2, result.output
        assert "momentum, momentum_6m, random" in result.output
    assert loader.calls == []


def test_audit_rejects_bad_dates(universe_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_prices_cached", FakeLoader(_prices_only()))
    args = _audit_args(universe_file, "--signal", "momentum")
    args[args.index("2022-01-01")] = "2020-01-01"
    assert runner.invoke(app, args).exit_code == 2


def test_audit_stops_on_sanity_failure(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _prices_only()
    closes = data.closes.copy()
    closes.iloc[100, 2] = -1.0
    monkeypatch.setattr(
        cli, "load_prices_cached", FakeLoader(MarketData(opens=data.opens, closes=closes))
    )
    out = tmp_path / "reports"
    result = runner.invoke(
        app, _audit_args(universe_file, "--signal", "momentum", "--out", str(out))
    )
    assert result.exit_code == 1, result.output
    assert "sanity checks failed" in result.output
    assert "non_positive" in result.output
    assert not out.exists()


# --- ledger record / score / verify ---------------------------------------------------------

UTC = dt.UTC
# Tuesday 2024-12-31 16:30 New York: that session has closed, the next opens 2025-01-02.
AFTER_CLOSE = dt.datetime(2024, 12, 31, 21, 30, tzinfo=UTC)


class WindowLoader(FakeLoader):
    """Like ``FakeLoader`` but returns only the requested ``[start, end)`` window."""

    def __call__(
        self,
        tickers: Sequence[str],
        start: str,
        end: str,
        cache_dir: Path,
        *,
        refresh: bool = False,
    ) -> tuple[MarketData, PriceSource]:
        full, source = super().__call__(tickers, start, end, cache_dir, refresh=refresh)
        keep = (full.dates >= pd.Timestamp(start)) & (full.dates < pd.Timestamp(end))
        window = MarketData(
            opens=full.opens.loc[keep, list(tickers)], closes=full.closes.loc[keep, list(tickers)]
        )
        return window, source


def _clock(monkeypatch: pytest.MonkeyPatch, *times: dt.datetime) -> None:
    """Make ``cli._now`` return ``times`` in turn, then keep returning the last one."""
    queue = list(times)

    def now() -> dt.datetime:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(cli, "_now", now)


def _record(universe: Path, ledger: Path, signal: str = "momentum") -> list[str]:
    return [
        "ledger",
        "record",
        "--signal",
        signal,
        "--universe",
        str(universe),
        "--ledger",
        str(ledger),
    ]


def test_ledger_record_appends_latest_session(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = session_prices(dt.date(2024, 12, 31))
    loader = WindowLoader(data)
    monkeypatch.setattr(cli, "load_prices_cached", loader)
    _clock(monkeypatch, AFTER_CLOSE)
    ledger = tmp_path / "records" / "ledger.jsonl"

    result = runner.invoke(app, _record(universe_file, ledger))
    assert result.exit_code == 0, result.output
    assert "Recorded" in result.output
    start = (dt.date(2024, 12, 31) - dt.timedelta(days=cli.RECORD_HISTORY_DAYS)).isoformat()
    assert loader.calls == [(sorted(DEFAULT_TICKERS), start, "2025-01-01", True)]

    (entry,) = Ledger(ledger).entries()
    assert (entry.signal, entry.universe, entry.top_k) == ("momentum", "test_universe", 3)
    assert entry.as_of == dt.date(2024, 12, 31)
    assert entry.made_at == AFTER_CLOSE
    expected = MomentumSignal().compute(data).iloc[-1]
    assert entry.scores == pytest.approx({str(t): float(v) for t, v in expected.items()})

    # Same session again: nothing appended, nothing downloaded.
    again = runner.invoke(app, _record(universe_file, ledger))
    assert again.exit_code == 0, again.output
    assert "Already recorded" in again.output
    assert len(Ledger(ledger).entries()) == 1
    assert len(loader.calls) == 1

    # A different signal on the same session is its own entry.
    other = runner.invoke(app, _record(universe_file, ledger, signal="random"))
    assert other.exit_code == 0, other.output
    assert [e.signal for e in Ledger(ledger).entries()] == ["momentum", "random"]


def test_ledger_record_on_a_holiday_after_recording(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = WindowLoader(session_prices(dt.date(2024, 12, 31)))
    monkeypatch.setattr(cli, "load_prices_cached", loader)
    ledger = tmp_path / "ledger.jsonl"
    _clock(monkeypatch, AFTER_CLOSE)
    assert runner.invoke(app, _record(universe_file, ledger)).exit_code == 0

    # New Year's Day: no session, and 12-31 is already recorded.
    _clock(monkeypatch, dt.datetime(2025, 1, 1, 21, 30, tzinfo=UTC))
    result = runner.invoke(app, _record(universe_file, ledger))
    assert result.exit_code == 0, result.output
    assert "2025-01-01 is not an NYSE session" in result.output
    assert "Already recorded" in result.output
    assert len(Ledger(ledger).entries()) == 1
    assert len(loader.calls) == 1


def test_ledger_record_skips_when_latest_bar_is_missing(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The provider has not published 12-31 yet.
    monkeypatch.setattr(
        cli, "load_prices_cached", WindowLoader(session_prices(dt.date(2024, 12, 30)))
    )
    _clock(monkeypatch, AFTER_CLOSE)
    ledger = tmp_path / "ledger.jsonl"
    result = runner.invoke(app, _record(universe_file, ledger))
    assert result.exit_code == 0, result.output
    assert "not available yet" in result.output
    assert Ledger(ledger).entries() == []


def test_ledger_record_too_late(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = WindowLoader(session_prices(dt.date(2024, 12, 31)))
    monkeypatch.setattr(cli, "load_prices_cached", loader)
    ledger = tmp_path / "ledger.jsonl"

    # During the 2025-01-02 session: 12-31 is the last completed session, but its
    # prediction window closed at the 01-02 open.
    _clock(monkeypatch, dt.datetime(2025, 1, 2, 15, 0, tzinfo=UTC))
    result = runner.invoke(app, _record(universe_file, ledger))
    assert result.exit_code == 1
    assert "Too late" in result.output
    assert loader.calls == []

    # Started in time, but the entry would be written after the deadline: the
    # ledger itself refuses it.
    _clock(monkeypatch, AFTER_CLOSE, dt.datetime(2025, 1, 2, 14, 30, tzinfo=UTC))
    late = runner.invoke(app, _record(universe_file, ledger))
    assert late.exit_code == 1
    assert "Not recorded" in late.output and "too late" in late.output
    assert Ledger(ledger).entries() == []


def test_ledger_record_rejects_bad_input(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = WindowLoader(session_prices(dt.date(2024, 12, 31)))
    monkeypatch.setattr(cli, "load_prices_cached", loader)
    _clock(monkeypatch, AFTER_CLOSE)
    ledger = tmp_path / "ledger.jsonl"
    assert runner.invoke(app, _record(universe_file, ledger, signal="mention_spike")).exit_code == 2
    ledger.write_text("not json\n", encoding="utf-8")
    assert runner.invoke(app, _record(universe_file, ledger)).exit_code == 1
    assert loader.calls == []


def _record_days(
    days: list[dt.date], universe: Path, ledger: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for day in days:
        monkeypatch.setattr(
            cli, "load_prices_cached", WindowLoader(session_prices(dt.date(2024, 12, 31)))
        )
        _clock(monkeypatch, (session_close_utc(day) + pd.Timedelta(minutes=30)).to_pydatetime())
        result = runner.invoke(app, _record(universe, ledger))
        assert result.exit_code == 0, result.output
        assert "Recorded" in result.output


def _score(ledger: Path, outcomes: Path) -> list[str]:
    return ["ledger", "score", "--ledger", str(ledger), "--outcomes", str(outcomes)]


def test_ledger_score_appends_outcomes_once(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, outcomes = tmp_path / "ledger.jsonl", tmp_path / "outcomes.jsonl"
    days = [dt.date(2024, 12, d) for d in (20, 23, 24, 26)]
    _record_days(days, universe_file, ledger, monkeypatch)

    data = session_prices(dt.date(2024, 12, 31))
    loader = WindowLoader(data)
    monkeypatch.setattr(cli, "load_prices_cached", loader)
    # Friday 12-27 after the close: entries up to 12-24 have exited (12-24 exits at the
    # 12-27 open); the 12-26 entry is still held.
    _clock(monkeypatch, dt.datetime(2024, 12, 27, 22, 0, tzinfo=UTC))
    result = runner.invoke(app, _score(ledger, outcomes))
    assert result.exit_code == 0, result.output
    assert "Scored 3 entries; 1 pending" in result.output
    assert loader.calls == [(sorted(DEFAULT_TICKERS), "2024-12-10", "2024-12-28", True)]

    records = OutcomeLog(outcomes).records()
    entries = Ledger(ledger).entries()
    assert [r.entry_seq for r in records] == [0, 1, 2]
    frame = pd.DataFrame(
        [e.scores for e in entries],
        index=pd.DatetimeIndex([pd.Timestamp(e.as_of) for e in entries]),
    )
    net = run_backtest(frame, data, BacktestConfig(top_k=3, cost_bps=10.0))
    gross = run_backtest(frame, data, BacktestConfig(top_k=3, cost_bps=0.0))
    for record in records:
        assert record.entered == holding_window(record.as_of)[0]
        assert record.net_return == pytest.approx(net.returns.loc[pd.Timestamp(record.entered)])
        assert record.gross_return == pytest.approx(gross.returns.loc[pd.Timestamp(record.entered)])

    # Nothing new has exited: no download, nothing appended.
    again = runner.invoke(app, _score(ledger, outcomes))
    assert again.exit_code == 0, again.output
    assert "Nothing to score" in again.output
    assert len(loader.calls) == 1

    # After the 12-30 open the last entry has exited too.
    _clock(monkeypatch, dt.datetime(2024, 12, 30, 22, 0, tzinfo=UTC))
    later = runner.invoke(app, _score(ledger, outcomes))
    assert later.exit_code == 0, later.output
    assert [r.entry_seq for r in OutcomeLog(outcomes).records()] == [0, 1, 2, 3]

    verified = runner.invoke(app, ["ledger", "verify", str(ledger), "--outcomes", str(outcomes)])
    assert verified.exit_code == 0, verified.output
    assert "4 entries verified" in verified.output
    assert "4 outcomes verified" in verified.output


def test_ledger_score_fails_loudly_on_a_price_gap(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, outcomes = tmp_path / "ledger.jsonl", tmp_path / "outcomes.jsonl"
    _record_days([dt.date(2024, 12, 20)], universe_file, ledger, monkeypatch)
    data = session_prices(dt.date(2024, 12, 31))
    keep = data.dates != pd.Timestamp("2024-12-23")
    holed = MarketData(opens=data.opens[keep], closes=data.closes[keep])
    monkeypatch.setattr(cli, "load_prices_cached", WindowLoader(holed))
    _clock(monkeypatch, dt.datetime(2024, 12, 27, 22, 0, tzinfo=UTC))
    result = runner.invoke(app, _score(ledger, outcomes))
    assert result.exit_code == 1
    assert "could not be scored" in result.output
    assert "no bar for 2024-12-23" in result.output
    assert OutcomeLog(outcomes).records() == []


def test_ledger_score_without_a_ledger(tmp_path: Path) -> None:
    result = runner.invoke(app, _score(tmp_path / "none.jsonl", tmp_path / "o.jsonl"))
    assert result.exit_code == 0
    assert "nothing to score" in result.output


def test_ledger_verify_checks_outcomes(
    tmp_path: Path, universe_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, outcomes = tmp_path / "ledger.jsonl", tmp_path / "outcomes.jsonl"
    _record_days([dt.date(2024, 12, 20)], universe_file, ledger, monkeypatch)
    verify = ["ledger", "verify", str(ledger), "--outcomes", str(outcomes)]
    missing = runner.invoke(app, verify)
    assert missing.exit_code == 1
    assert "No outcomes file" in missing.output

    monkeypatch.setattr(
        cli, "load_prices_cached", WindowLoader(session_prices(dt.date(2024, 12, 31)))
    )
    _clock(monkeypatch, dt.datetime(2024, 12, 27, 22, 0, tzinfo=UTC))
    assert runner.invoke(app, _score(ledger, outcomes)).exit_code == 0
    assert runner.invoke(app, verify).exit_code == 0

    unchecked = runner.invoke(app, ["ledger", "verify", str(ledger)])
    assert unchecked.exit_code == 0
    assert "Outcomes not checked" in unchecked.output

    text = outcomes.read_text(encoding="utf-8")
    record = json.loads(text)
    record["net_return"] = record["net_return"] + 0.01
    outcomes.write_text(json.dumps(record) + "\n", encoding="utf-8")
    tampered = runner.invoke(app, verify)
    assert tampered.exit_code == 1
    assert "Outcome verification failed" in tampered.output
    # Scoring refuses to extend a tampered outcomes file.
    assert runner.invoke(app, _score(ledger, outcomes)).exit_code == 1


def test_collect_reddit_skips_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SIGAUDIT_REDDIT_CLIENT_ID", raising=False)
    monkeypatch.delenv("SIGAUDIT_REDDIT_CLIENT_SECRET", raising=False)
    monkeypatch.setenv("SIGAUDIT_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    universe = tmp_path / "u.txt"
    universe.write_text("AAPL\n")
    try:
        result = CliRunner().invoke(app, ["collect", "reddit", "--universe", str(universe)])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0
    assert "skipped: SIGAUDIT_REDDIT_CLIENT_ID/SECRET not set" in result.output
    assert not (tmp_path / "data").exists()


def test_momentum_6m_is_the_preregistered_signal() -> None:
    from signal_audit import cli
    from signal_audit.signals.examples import MomentumSignal

    signal = cli.PRICE_SIGNALS["momentum_6m"]()
    assert isinstance(signal, MomentumSignal)
    assert (signal.lookback, signal.name) == (126, "momentum_6m")


def test_record_history_covers_every_price_signal_lookback() -> None:
    # Sessions to calendar days: at most 5 sessions per 7 days, plus a month of
    # holiday and early-close room. Too little history means no score at all.
    from signal_audit import cli

    for name, make in cli.PRICE_SIGNALS.items():
        lookback = getattr(make(), "lookback", 0)
        needed = lookback * 7 // 5 + 30
        assert needed <= cli.RECORD_HISTORY_DAYS, name


def test_ledger_wait_for_close_sleeps_until_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(cli, "_sleep", slept.append)
    _clock(monkeypatch, dt.datetime(2026, 12, 15, 17, 0, tzinfo=dt.UTC))
    result = runner.invoke(app, ["ledger", "wait-for-close"])
    assert result.exit_code == 0, result.output
    assert slept == [285 * 60]


def test_ledger_wait_for_close_does_not_wait_when_close_is_far(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []
    monkeypatch.setattr(cli, "_sleep", slept.append)
    _clock(monkeypatch, dt.datetime(2026, 12, 15, 9, 0, tzinfo=dt.UTC))
    result = runner.invoke(app, ["ledger", "wait-for-close"])
    assert result.exit_code == 0, result.output
    assert slept == []


# --- audit-text ------------------------------------------------------------------------------


def _text_args(source: str, universe: Path, *extra: str) -> list[str]:
    return [
        "audit-text",
        "--source",
        source,
        "--universe",
        str(universe),
        "--start",
        "2023-12-01",
        "--end",
        "2024-07-01",
        "--permutations",
        "20",
        *extra,
    ]


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "cache"
    monkeypatch.setenv("SIGAUDIT_DATA_DIR", str(path))
    get_settings.cache_clear()
    yield path  # type: ignore[misc]
    get_settings.cache_clear()


def _write_edgar_cache(data_dir: Path, prices: MarketData) -> None:
    """One 8-K per ticker per session at 15:00 New York, with a tone the fixture reads."""
    import hashlib

    import numpy as np

    from signal_audit.data.adapters.edgar import INDEX_COLUMNS
    from signal_audit.sessions import NEW_YORK, decision_session

    rng = np.random.default_rng(0)
    rows = []
    for day in prices.dates:
        stamp = pd.Timestamp(
            dt.datetime.combine(day.date(), dt.time(15, 0), tzinfo=NEW_YORK)
        ).tz_convert("UTC")
        for i, ticker in enumerate(prices.tickers):
            cik = f"{i + 1:010d}"
            accession = f"{cik}-{day:%Y%m%d}"
            text = f"Item 8.01. synthetic filing {accession}: tone {rng.uniform(-1, 1):+.4f}"
            path = data_dir / "edgar" / "filings" / cik / f"{accession}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            rows.append(
                {
                    "ticker": ticker,
                    "cik": cik,
                    "accession": accession,
                    "form": "8-K",
                    "is_amendment": False,
                    "items": "8.01",
                    "filing_date": day.date().isoformat(),
                    "event_time": stamp,
                    "knowledge_time": stamp,
                    "session": decision_session(stamp).isoformat(),
                    "url": "https://example.invalid",
                    "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "n_chars": len(text),
                }
            )
    pd.DataFrame(rows, columns=INDEX_COLUMNS).to_parquet(data_dir / "edgar" / "index.parquet")


def test_audit_text_skips_without_cached_data(
    tmp_path: Path, universe_file: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = FakeLoader(_prices_only())
    monkeypatch.setattr(cli, "load_prices_cached", loader)
    edgar = runner.invoke(app, _text_args("edgar", universe_file))
    assert edgar.exit_code == 0, edgar.output
    flat = " ".join(edgar.output.split())  # Rich wraps long paths
    assert "SKIPPED" in flat and "make edgar-8k" in flat
    reddit = runner.invoke(
        app, _text_args("reddit", universe_file, "--aggregates", str(tmp_path / "none"))
    )
    assert reddit.exit_code == 0, reddit.output
    flat = " ".join(reddit.output.split())
    assert "SKIPPED" in flat and "make arctic-reddit" in flat
    assert loader.calls == []
    assert runner.invoke(app, _text_args("news", universe_file)).exit_code == 2


def test_audit_text_skips_an_unavailable_model(
    universe_file: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from signal_audit.sentiment.base import ModelUnavailable

    prices = session_prices(dt.date(2024, 6, 28), n_days=150)
    _write_edgar_cache(data_dir, prices)

    def unavailable() -> object:
        raise ModelUnavailable("transformers/torch not installed")

    monkeypatch.setitem(cli.TEXT_MODELS, "finbert", unavailable)
    monkeypatch.setattr(cli, "load_prices_cached", FakeLoader(prices))
    result = runner.invoke(app, _text_args("edgar", universe_file))
    assert result.exit_code == 0, result.output
    assert "SKIPPED finbert: transformers/torch not installed" in result.output


def test_audit_text_edgar_writes_a_report_and_caches_scores(
    tmp_path: Path, universe_file: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_text import ToneFixtureModel

    prices = session_prices(dt.date(2024, 6, 28), n_days=150)
    _write_edgar_cache(data_dir, prices)
    models: list[ToneFixtureModel] = []

    def factory() -> ToneFixtureModel:
        models.append(ToneFixtureModel())
        return models[-1]

    monkeypatch.setitem(cli.TEXT_MODELS, "finbert", factory)
    monkeypatch.setattr(cli, "load_prices_cached", FakeLoader(prices))
    out = tmp_path / "reports"
    result = runner.invoke(app, _text_args("edgar", universe_file, "--out", str(out)))
    assert result.exit_code == 0, result.output
    report = json.loads((out / "edgar_sentiment_tone_fixture_test_universe.json").read_text())
    assert report["leak"]["passed"]
    assert any(c.startswith("Filings scored: 1200; failed: 0") for c in report["data_checks"])
    assert any("Survivorship bias not controlled" in c for c in report["checks_not_run"])
    assert "scored by test-fixture/tone" in report["data_source"]
    assert models[0].calls >= 1
    assert (data_dir / "sentiment_scores" / "test-fixture_tone.jsonl").exists()

    again = runner.invoke(app, _text_args("edgar", universe_file))
    assert again.exit_code == 0, again.output
    assert models[1].calls == 0  # every filing came from the score cache


def test_audit_text_reddit_runs_on_aggregates(
    tmp_path: Path, universe_file: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    prices = session_prices(dt.date(2024, 6, 28), n_days=150)
    rng = np.random.default_rng(1)
    sessions = prices.dates
    frame = pd.DataFrame(
        {
            "session": np.repeat(sessions, len(prices.tickers)),
            "ticker": np.tile(prices.tickers, len(sessions)),
            "n_posts": rng.poisson(4, len(sessions) * len(prices.tickers)),
        }
    )
    frame["n_unique_authors"] = frame["n_posts"]
    aggregates = tmp_path / "aggregates"
    aggregates.mkdir()
    name = f"{sessions[0]:%Y%m%d}_{sessions[-1] + pd.Timedelta(days=1):%Y%m%d}_stocks.parquet"
    frame.to_parquet(aggregates / name, index=False)
    monkeypatch.setattr(cli, "load_prices_cached", FakeLoader(prices))
    out = tmp_path / "reports"
    result = runner.invoke(
        app,
        _text_args("reddit", universe_file, "--aggregates", str(aggregates), "--out", str(out)),
    )
    assert result.exit_code == 0, result.output
    report = json.loads((out / "reddit_attention_test_universe.json").read_text())
    assert report["leak"]["passed"]
    assert any("Complete sessions covered" in c for c in report["data_checks"])

    conflicting = frame.assign(n_unique_authors=frame["n_unique_authors"] + 1)
    other = f"{sessions[0]:%Y%m%d}_{sessions[-1]:%Y%m%d}_stocks.parquet"
    conflicting.to_parquet(aggregates / other, index=False)
    clash = runner.invoke(app, _text_args("reddit", universe_file, "--aggregates", str(aggregates)))
    assert clash.exit_code == 1
    assert "conflicting counts" in clash.output


def test_audit_text_fails_when_the_edgar_cache_lost_its_texts(
    tmp_path: Path, universe_file: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    prices = session_prices(dt.date(2024, 6, 28), n_days=150)
    _write_edgar_cache(data_dir, prices)
    shutil.rmtree(data_dir / "edgar" / "filings")
    monkeypatch.setattr(cli, "load_prices_cached", FakeLoader(prices))
    result = runner.invoke(app, _text_args("edgar", universe_file))
    assert result.exit_code == 1, result.output
    assert "cached" in result.output and "incomplete" in " ".join(result.output.split())


def test_running_the_module_registers_every_command() -> None:
    # The __main__ guard must come after the last command, or later ones are missing.
    result = subprocess.run(
        [sys.executable, "-m", "signal_audit.cli", "site", "build", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
