"""Point-in-time documents to a daily score frame.

Every text signal goes through ``daily_text_scores``. A document with a value
(a sentiment score, say) affects only sessions on or after its decision
session: the first session whose close is at or after its ``knowledge_time``
(``signal_audit.sessions.decision_session`` on NYSE sessions;
``assign_sessions`` against the dataset's own dates, so synthetic weekday data
follows the same rule). A filing accepted at 17:00 New York therefore counts
for the next session, never the day it was filed.

Per (session, ticker) the score is the mean value of the documents decided
that session. With ``carry_sessions`` > 0, documents from up to that many
earlier sessions also count, each weighted by ``0.5 ** (age / halflife)``
where ``age`` is the number of sessions since its decision session. Only
earlier rows feed later ones, so the frame is leak-proof by construction:
removing the future cannot change any past row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from signal_audit.data.market import MarketData
from signal_audit.sessions import NEW_YORK, assign_sessions

DocumentTiming = Literal["knowledge_time", "event_date"]


def document_positions(
    frame: pd.DataFrame, dates: pd.DatetimeIndex, by: DocumentTiming = "knowledge_time"
) -> npt.NDArray[np.intp]:
    """Row of ``dates`` each document first counts on; ``len(dates)`` if after the last.

    ``by="knowledge_time"`` (honest) uses the decision session of
    ``knowledge_time``. ``by="event_date"`` uses the New York calendar date of
    ``event_time`` (the next date in ``dates`` if that day has no row): a
    filing accepted after the close, or a post seen days later, lands on the
    day it happened. That is a look-ahead bug, kept here only so the planted
    leak in ``signals/planted.py`` can use it.
    """
    if by == "knowledge_time":
        return assign_sessions(frame["knowledge_time"], dates)
    if by == "event_date":
        local = pd.DatetimeIndex(frame["event_time"]).tz_convert(NEW_YORK).tz_localize(None)
        days = local.normalize().as_unit("ns").asi8
        rows = pd.DatetimeIndex(dates).as_unit("ns").asi8
        return np.asarray(np.searchsorted(rows, days, side="left"), dtype=np.intp)
    raise ValueError(f"unknown document timing {by!r}")


def daily_text_scores(
    documents: pd.DataFrame,
    dates: pd.DatetimeIndex,
    tickers: list[str],
    *,
    value_column: str = "value",
    by: DocumentTiming = "knowledge_time",
    carry_sessions: int = 0,
    halflife: float = 1.0,
    min_docs: int = 1,
) -> pd.DataFrame:
    """Score frame (``dates`` x ``tickers``) from documents with a numeric value.

    ``documents`` needs ``ticker``, ``knowledge_time`` (or ``event_time`` for
    ``by="event_date"``) and ``value_column``. A cell is NaN (no opinion) when
    fewer than ``min_docs`` documents fall in its window. Documents after the
    last date or for tickers outside ``tickers`` are ignored. A NaN value
    raises ``ValueError``: drop failed documents first and count them.
    """
    if carry_sessions < 0:
        raise ValueError("carry_sessions cannot be negative")
    if halflife <= 0:
        raise ValueError("halflife must be positive")
    if min_docs < 1:
        raise ValueError("min_docs must be at least 1")
    n_dates, n_tickers = len(dates), len(tickers)
    empty = pd.DataFrame(np.nan, index=dates, columns=tickers)
    if documents.empty or n_dates == 0:
        return empty

    values = documents[value_column].to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError(f"{value_column!r} has NaN values; drop failed documents first")
    rows = document_positions(documents, dates, by)
    columns = pd.Index(tickers).get_indexer(pd.Index(documents["ticker"]))
    keep = (rows < n_dates) & (columns >= 0)
    rows, columns, values = rows[keep], columns[keep], values[keep]

    sums = np.zeros((n_dates, n_tickers))
    counts = np.zeros((n_dates, n_tickers))
    np.add.at(sums, (rows, columns), values)
    np.add.at(counts, (rows, columns), 1.0)

    weighted_sums, weighted_counts, docs_in_window = sums.copy(), counts.copy(), counts.copy()
    for age in range(1, min(carry_sessions, n_dates - 1) + 1):
        weight = 0.5 ** (age / halflife)
        weighted_sums[age:] += weight * sums[:-age]
        weighted_counts[age:] += weight * counts[:-age]
        docs_in_window[age:] += counts[:-age]

    with np.errstate(invalid="ignore", divide="ignore"):
        means = weighted_sums / weighted_counts
    scores = np.where(docs_in_window >= min_docs, means, np.nan)
    return pd.DataFrame(scores, index=dates, columns=tickers)


@dataclass(frozen=True)
class DocumentSentimentSignal:
    """Mean of a precomputed per-document score, by decision session.

    Reads ``value_column`` from ``data.documents`` (the synthetic market's
    ``sentiment``, or scores a model produced earlier). No model is involved,
    so the model-cutoff check does not apply.
    """

    value_column: str = "sentiment"
    carry_sessions: int = 0
    halflife: float = 1.0
    min_docs: int = 1
    name: str = "document_sentiment"

    def compute(self, data: MarketData) -> pd.DataFrame:
        return document_value_scores(self, data, by="knowledge_time")


def document_value_scores(
    signal: DocumentSentimentSignal, data: MarketData, *, by: DocumentTiming
) -> pd.DataFrame:
    """``daily_text_scores`` on ``data.documents`` with ``signal``'s settings."""
    if data.documents is None or len(data.documents) == 0:
        return pd.DataFrame(np.nan, index=data.dates, columns=data.tickers)
    frame = data.documents.frame
    if signal.value_column not in frame.columns:
        raise ValueError(f"documents have no {signal.value_column!r} column")
    return daily_text_scores(
        frame,
        data.dates,
        data.tickers,
        value_column=signal.value_column,
        by=by,
        carry_sessions=signal.carry_sessions,
        halflife=signal.halflife,
        min_docs=signal.min_docs,
    )
