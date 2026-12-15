"""Reddit abnormal attention and the Arctic Shift aggregate merge."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from signal_audit.audit.leakage import truncation_test
from signal_audit.data.adapters.arctic_shift import (
    AggregateFile,
    MergedAggregates,
    attention_store,
    covered_sessions,
    merge_aggregates,
    parse_aggregate_name,
)
from signal_audit.data.market import MarketData
from signal_audit.sessions import session_close_utc
from signal_audit.signals.attention import RedditAttentionSignal, abnormal_attention
from tests.conftest import session_prices


def test_abnormal_attention_uses_strictly_past_sessions() -> None:
    counts = pd.DataFrame({"A": [0.0, 1.0, 3.0, 7.0, 0.0]})
    scores = abnormal_attention(counts, window=2)
    level = np.log1p(counts["A"].to_numpy())
    assert scores["A"].iloc[:2].isna().all()
    assert scores["A"].iloc[2] == pytest.approx(level[2] - (level[0] + level[1]) / 2)
    assert scores["A"].iloc[3] == pytest.approx(level[3] - (level[1] + level[2]) / 2)
    assert scores["A"].iloc[4] == pytest.approx(level[4] - (level[2] + level[3]) / 2)


def test_abnormal_attention_needs_a_full_known_history() -> None:
    counts = pd.DataFrame({"A": [1.0, np.nan, 1.0, 1.0, 1.0, 1.0]})
    scores = abnormal_attention(counts, window=2)
    assert scores["A"].iloc[:4].isna().all()
    assert scores["A"].iloc[4] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        abnormal_attention(counts, window=0)


def test_constant_attention_scores_zero() -> None:
    counts = pd.DataFrame({"A": [5.0] * 30})
    assert (abnormal_attention(counts, window=20)["A"].iloc[20:] == 0).all()


# --- Aggregate files -----------------------------------------------------------------


def test_parse_aggregate_name() -> None:
    start, end, subs = parse_aggregate_name("20240102_20240109_investing-stocks.parquet")
    assert start == pd.Timestamp("2024-01-02", tz="UTC")
    assert end == pd.Timestamp("2024-01-09", tz="UTC")
    assert subs == "investing-stocks"
    for bad in ("x.parquet", "20240109_20240102_stocks.parquet"):
        with pytest.raises(ValueError):
            parse_aggregate_name(bad)


def test_covered_sessions_drop_partial_edges() -> None:
    sessions = covered_sessions(
        pd.Timestamp("2024-01-02", tz="UTC"), pd.Timestamp("2024-01-09", tz="UTC")
    )
    # Jan 2's window starts at the Dec 29 close (before the fetch); Jan 9's ends after it.
    assert [d.date() for d in sessions] == [dt.date(2024, 1, d) for d in (3, 4, 5, 8)]


def _file(name: str, rows: list[tuple[str, str, int, int]]) -> AggregateFile:
    start, end, subs = parse_aggregate_name(name)
    frame = pd.DataFrame(rows, columns=["session", "ticker", "n_posts", "n_unique_authors"])
    frame["session"] = pd.to_datetime(frame["session"])
    return AggregateFile(name, start, end, subs, frame)


A = "20240102_20240109_stocks.parquet"
B = "20240105_20240117_stocks.parquet"


def test_merge_fills_zeros_and_deduplicates_overlaps() -> None:
    first = _file(A, [("2024-01-08", "XLK", 2, 2), ("2024-01-02", "XLK", 9, 9)])
    second = _file(B, [("2024-01-08", "XLK", 2, 2), ("2024-01-10", "XLF", 1, 1)])
    merged = merge_aggregates([second, first], ["XLK", "XLF"])
    assert merged.subreddits == "stocks"
    assert [d.date().day for d in merged.sessions] == [3, 4, 5, 8, 9, 10, 11, 12, 16]
    frame = merged.frame.set_index(["session", "ticker"])
    assert frame.loc[(pd.Timestamp("2024-01-08"), "XLK"), "n_unique_authors"] == 2
    assert frame.loc[(pd.Timestamp("2024-01-10"), "XLF"), "n_unique_authors"] == 1
    assert frame.loc[(pd.Timestamp("2024-01-03"), "XLF"), "n_posts"] == 0
    assert (pd.Timestamp("2024-01-02"), "XLK") not in frame.index  # partial edge dropped
    assert len(merged.frame) == 9 * 2
    again = merge_aggregates([first, second], ["XLK", "XLF"])
    pd.testing.assert_frame_equal(merged.frame, again.frame)


def test_merge_rejects_conflicting_counts() -> None:
    first = _file(A, [("2024-01-08", "XLK", 2, 2)])
    second = _file(B, [("2024-01-08", "XLK", 3, 3)])
    with pytest.raises(ValueError, match=f"conflicting counts for 2024-01-08 XLK.*{A}.*{B}"):
        merge_aggregates([first, second], ["XLK"])
    # A zero in one file against a count in the other is a conflict too.
    silent = _file(B, [("2024-01-08", "XLF", 1, 1)])
    with pytest.raises(ValueError, match="conflicting counts for 2024-01-08 XLF"):
        merge_aggregates([first, silent], ["XLK", "XLF"])


def test_merge_needs_one_subreddit_set() -> None:
    stocks = _file(A, [("2024-01-08", "XLK", 2, 2)])
    wsb = _file("20240102_20240109_wallstreetbets.parquet", [("2024-01-08", "XLK", 5, 4)])
    with pytest.raises(ValueError, match="several subreddit sets"):
        merge_aggregates([stocks, wsb], ["XLK"])
    chosen = merge_aggregates([stocks, wsb], ["XLK"], subreddits="WallStreetBets")
    assert chosen.files == [wsb.name]
    with pytest.raises(ValueError, match="no aggregates for subreddit set"):
        merge_aggregates([stocks], ["XLK"], subreddits="investing")


def test_attention_store_is_known_at_each_close() -> None:
    merged = merge_aggregates([_file(A, [("2024-01-08", "XLK", 2, 2)])], ["XLK"])
    frame = attention_store(merged).frame
    row = frame[frame["session"] == pd.Timestamp("2024-01-08")].iloc[0]
    assert row["knowledge_time"] == session_close_utc(dt.date(2024, 1, 8))


# --- The signal on a market ----------------------------------------------------------


def _attention_market(n_days: int = 140) -> MarketData:
    prices = session_prices(dt.date(2024, 6, 28), n_days=n_days)
    rng = np.random.default_rng(4)
    sessions = prices.dates[5:]  # the first five sessions were not fetched
    frame = pd.DataFrame(
        {
            "session": np.repeat(sessions, len(prices.tickers)),
            "ticker": np.tile(prices.tickers, len(sessions)),
            "n_posts": rng.poisson(5, len(sessions) * len(prices.tickers)),
        }
    )
    frame["n_unique_authors"] = frame["n_posts"]
    merged = MergedAggregates("s", frame, pd.DatetimeIndex(sessions), ["x"])
    return MarketData(prices.opens, prices.closes, documents=attention_store(merged))


def test_reddit_attention_signal_passes_truncation_and_respects_coverage() -> None:
    data = _attention_market()
    signal = RedditAttentionSignal(window=20)
    scores = signal.compute(data)
    assert scores.iloc[: 5 + 20].isna().all().all()  # five uncovered sessions + window
    assert scores.iloc[25:].notna().all().all()
    report = truncation_test(signal, data)
    assert report.passed, report


def test_reddit_attention_needs_aggregate_columns(market: MarketData) -> None:
    with pytest.raises(ValueError, match="n_unique_authors"):
        RedditAttentionSignal().compute(market)
