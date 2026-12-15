"""Point-in-time text to daily scores, the event-date planted leak, and the end-to-end path."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from signal_audit.audit.leakage import truncation_test
from signal_audit.audit.report import Verdict
from signal_audit.audit.runner import audit_signal
from signal_audit.data.market import MarketData
from signal_audit.data.pit import PointInTimeStore
from signal_audit.data.synthetic import synthetic_text_market
from signal_audit.sentiment.base import Prediction, PredictionResult
from signal_audit.sessions import NEW_YORK, decision_session, sessions_between
from signal_audit.signals.planted import EventDateSentimentSignal
from signal_audit.signals.sentiment import EdgarSentimentSignal
from signal_audit.signals.text import (
    DocumentSentimentSignal,
    daily_text_scores,
    document_positions,
)
from tests.conftest import session_prices

DATES = sessions_between(dt.date(2024, 3, 4), dt.date(2024, 3, 8))  # Mon to Fri
TICKERS = ["A", "B"]


def _ny(day: int, hour: int, minute: int = 0) -> pd.Timestamp:
    return pd.Timestamp(dt.datetime(2024, 3, day, hour, minute, tzinfo=NEW_YORK)).tz_convert("UTC")


def _docs(
    rows: list[tuple[str, pd.Timestamp, float]], late: pd.Timedelta | None = None
) -> pd.DataFrame:
    known = [r[1] + (late or pd.Timedelta(0)) for r in rows]
    return pd.DataFrame(
        {
            "ticker": [r[0] for r in rows],
            "event_time": pd.DatetimeIndex([r[1] for r in rows]),
            "knowledge_time": pd.DatetimeIndex(known),
            "value": [r[2] for r in rows],
        }
    )


def test_filing_after_the_close_counts_for_the_next_session() -> None:
    docs = _docs([("A", _ny(5, 17), 1.0), ("A", _ny(5, 15, 59), -1.0)])
    scores = daily_text_scores(docs, DATES, TICKERS)
    assert scores.loc["2024-03-05", "A"] == -1.0  # 15:59 ET: before that day's close
    assert scores.loc["2024-03-06", "A"] == 1.0  # 17:00 ET: first usable on the next session
    assert scores["B"].isna().all()
    assert scores.loc[["2024-03-04", "2024-03-07", "2024-03-08"], "A"].isna().all()


def test_mapping_matches_decision_session_on_nyse_sessions() -> None:
    rng = np.random.default_rng(1)
    start = pd.Timestamp("2024-03-01T21:00:01Z").value  # just after Friday's close
    stamps = pd.to_datetime(rng.integers(start, start + 8 * 86_400 * 10**9, 400), utc=True)
    docs = pd.DataFrame({"ticker": "A", "event_time": stamps, "knowledge_time": stamps})
    rows = document_positions(docs, DATES, "knowledge_time")
    for stamp, row in zip(stamps, rows, strict=True):
        expected = decision_session(stamp)
        if row < len(DATES):
            assert DATES[row].date() == expected
        else:
            assert expected > DATES[-1].date()


def test_event_date_mapping_uses_the_new_york_calendar_day() -> None:
    docs = _docs([("A", _ny(5, 17), 1.0), ("A", _ny(9, 10), 1.0)])  # Tue 17:00, Sat
    rows = document_positions(docs, DATES, "event_date")
    assert list(rows) == [1, len(DATES)]


def test_mean_of_same_session_documents_and_min_docs() -> None:
    docs = _docs([("A", _ny(4, 10), 1.0), ("A", _ny(4, 11), 0.0), ("B", _ny(4, 11), 0.5)])
    scores = daily_text_scores(docs, DATES, TICKERS)
    assert scores.loc["2024-03-04", "A"] == 0.5
    assert scores.loc["2024-03-04", "B"] == 0.5
    thin = daily_text_scores(docs, DATES, TICKERS, min_docs=2)
    assert thin.loc["2024-03-04", "A"] == 0.5
    assert np.isnan(thin.loc["2024-03-04", "B"])


def test_decay_carries_documents_forward_with_halving_weights() -> None:
    docs = _docs([("A", _ny(4, 10), 1.0), ("A", _ny(6, 10), 0.0)])
    scores = daily_text_scores(docs, DATES, TICKERS, carry_sessions=2, halflife=1.0)
    a = scores["A"].to_numpy()
    assert a[0] == 1.0
    assert a[1] == 1.0  # only the Monday document, weight 0.5
    assert a[2] == pytest.approx(0.25 / 1.25)  # Monday at 0.25, Wednesday at 1
    assert a[3] == pytest.approx(0.0)  # Monday aged out; Wednesday at 0.5
    assert a[4] == pytest.approx(0.0)
    assert np.isnan(scores.loc["2024-03-04", "B"])


def test_bad_inputs_fail_loudly() -> None:
    docs = _docs([("A", _ny(4, 10), float("nan"))])
    with pytest.raises(ValueError, match="NaN"):
        daily_text_scores(docs, DATES, TICKERS)
    ok = _docs([("A", _ny(4, 10), 1.0)])
    with pytest.raises(ValueError, match="carry_sessions"):
        daily_text_scores(ok, DATES, TICKERS, carry_sessions=-1)
    with pytest.raises(ValueError, match="halflife"):
        daily_text_scores(ok, DATES, TICKERS, halflife=0)
    with pytest.raises(ValueError, match="min_docs"):
        daily_text_scores(ok, DATES, TICKERS, min_docs=0)


# --- Truncation test on after-close filings ----------------------------------------------


def _after_close_market(n_days: int = 130) -> MarketData:
    """NYSE sessions with one 8-K a day per ticker, every one accepted at 17:00 New York."""
    prices = session_prices(dt.date(2024, 6, 28), n_days=n_days)
    rng = np.random.default_rng(2)
    rows = []
    for day in prices.dates:
        local = dt.datetime.combine(day.date(), dt.time(17, 0), tzinfo=NEW_YORK)
        for ticker in prices.tickers:
            stamp = pd.Timestamp(local).tz_convert("UTC")
            rows.append((ticker, stamp, stamp, float(rng.uniform(-1, 1))))
    frame = pd.DataFrame(rows, columns=["ticker", "event_time", "knowledge_time", "sentiment"])
    return MarketData(prices.opens, prices.closes, documents=PointInTimeStore(frame))


def test_honest_sentiment_passes_truncation_on_after_close_filings() -> None:
    data = _after_close_market()
    report = truncation_test(DocumentSentimentSignal(carry_sessions=3), data)
    assert report.passed, report


def test_event_date_leak_is_caught_on_after_close_filings() -> None:
    data = _after_close_market()
    report = truncation_test(EventDateSentimentSignal(), data)
    assert not report.passed
    for cut in report.cuts:  # the filing of the cut day itself changes
        assert cut.first_mismatch is not None and cut.first_mismatch[0] == cut.cut


def test_event_date_leak_is_caught_on_the_leak_suite_market(market: MarketData) -> None:
    assert truncation_test(DocumentSentimentSignal(), market).passed
    assert not truncation_test(EventDateSentimentSignal(), market).passed


# --- End to end: documents -> fixture model -> score frame -> audit -------------------


class ToneFixtureModel:
    """TEST FIXTURE ONLY. Reads the tone written into synthetic text; never a real model."""

    name = "tone_fixture"
    model_id = "test-fixture/tone"
    training_cutoff: dt.date | None = None
    cutoff_source: str | None = "test fixture"
    cost_usd = 0.0

    def __init__(self) -> None:
        self.calls = 0

    def estimate_cost_usd(self, texts: Sequence[str]) -> float:
        return 0.0

    def predict(self, texts: Sequence[str]) -> list[PredictionResult]:
        self.calls += 1
        out: list[PredictionResult] = []
        for text in texts:
            match = re.search(r"tone ([+-][0-9.]+)", text)
            assert match is not None, text
            tone = float(match.group(1))
            out.append(Prediction("positive" if tone > 0 else "negative", tone))
        return out


def test_synthetic_text_market_has_after_close_and_late_documents() -> None:
    data = synthetic_text_market(n_days=60)
    assert data.documents is not None
    frame = data.documents.frame
    local = frame["event_time"].dt.tz_convert(NEW_YORK)
    after_close = local.dt.hour >= 16
    assert 0.2 < after_close.mean() < 0.4
    late = frame["knowledge_time"] > frame["event_time"]
    assert 0.05 < late.mean() < 0.15
    same = synthetic_text_market(n_days=60, informative=False)
    pd.testing.assert_frame_equal(data.opens, same.opens)


def test_end_to_end_audit_finds_planted_information() -> None:
    data = synthetic_text_market(informative=True)
    report = audit_signal(EdgarSentimentSignal(ToneFixtureModel()), data, n_permutations=200)
    assert report.leak.passed
    assert report.permutation_p_value is not None and report.permutation_p_value <= 0.01
    assert report.verdict is Verdict.EDGE_SURVIVES
    assert report.model_cutoff is None  # the fixture declares no training cutoff


def test_end_to_end_audit_finds_nothing_in_noise_documents() -> None:
    data = synthetic_text_market(informative=False)
    report = audit_signal(EdgarSentimentSignal(ToneFixtureModel()), data, n_permutations=200)
    assert report.leak.passed
    assert report.permutation_p_value is not None and report.permutation_p_value > 0.2
    assert report.verdict is Verdict.NO_EDGE


def test_end_to_end_event_date_mapping_is_flagged_as_a_leak() -> None:
    data = synthetic_text_market(n_days=200)
    assert data.documents is not None
    frame = data.documents.frame
    frame["sentiment"] = [float(t.rsplit(" ", 1)[1]) for t in frame["text"]]
    scored = MarketData(data.opens, data.closes, documents=PointInTimeStore(frame))
    assert truncation_test(DocumentSentimentSignal(), scored).passed
    report = audit_signal(EventDateSentimentSignal(), scored, n_permutations=20)
    assert report.verdict is Verdict.LEAK_DETECTED
