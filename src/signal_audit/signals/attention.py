"""Abnormal Reddit attention from ticker-level daily aggregates.

The input is one record per (decision session, ticker) with ``n_unique_authors``
(see ``data.adapters.arctic_shift.attention_store``): ``knowledge_time`` is the
close of that session, since the count is complete only then. Sessions the
archive fetch did not fully cover have no record, and score NaN.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from signal_audit.data.market import MarketData
from signal_audit.sessions import assign_sessions

DEFAULT_WINDOW = 20


def abnormal_attention(counts: pd.DataFrame, window: int = DEFAULT_WINDOW) -> pd.DataFrame:
    """``log(1 + count)`` minus its mean over the ``window`` sessions strictly before.

    ``counts`` is sessions x tickers, NaN where the count is unknown. A cell is
    NaN unless its own count and all ``window`` previous counts are known.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    level: pd.DataFrame = counts.astype(float).apply(np.log1p)
    past = level.shift(1).rolling(window, min_periods=window).mean()
    return level - past


@dataclass(frozen=True)
class RedditAttentionSignal:
    """Abnormal attention: today's log distinct authors against its trailing mean."""

    window: int = DEFAULT_WINDOW
    column: str = "n_unique_authors"
    name: str = "reddit_attention"

    def compute(self, data: MarketData) -> pd.DataFrame:
        empty = pd.DataFrame(np.nan, index=data.dates, columns=data.tickers)
        if data.documents is None or len(data.documents) == 0:
            return empty
        frame = data.documents.frame
        if self.column not in frame.columns:
            raise ValueError(f"records have no {self.column!r} column; expected Reddit aggregates")
        position = assign_sessions(frame["knowledge_time"], data.dates)
        keep = (position < len(data.dates)) & frame["ticker"].isin(data.tickers).to_numpy()
        frame = frame[keep].assign(session=data.dates[position[keep]])
        if frame.duplicated(["session", "ticker"]).any():
            raise ValueError("more than one aggregate record for a (session, ticker)")
        counts = frame.pivot(index="session", columns="ticker", values=self.column)
        counts = counts.reindex(index=data.dates, columns=data.tickers)
        return abnormal_attention(counts, self.window)
