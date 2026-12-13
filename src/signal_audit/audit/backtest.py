"""Turns scores into portfolio returns under one fixed convention.

* A score for date T is known at the close of T.
* The resulting position is entered at the open of T+1.
* It earns the open-to-open return from T+1 to T+2.
* Costs are charged on turnover whenever weights change.

Signals never choose their own fill price. This is the only module that
converts scores into returns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from signal_audit.data.market import MarketData
from signal_audit.signals.base import align_scores


@dataclass(frozen=True)
class BacktestConfig:
    top_k: int = 3
    cost_bps: float = 10.0

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.cost_bps < 0:
            raise ValueError("cost_bps cannot be negative")


@dataclass(frozen=True)
class BacktestResult:
    returns: pd.Series  # net of costs, indexed by the session the position was entered
    gross_returns: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame  # weights held during each session


def target_weights(scores: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Long-only: 1/top_k in each of the top_k scored tickers, the rest in cash.

    If fewer than top_k tickers have a score, the remainder stays in cash rather
    than being concentrated into the names that do.
    """
    ranks = scores.rank(axis=1, ascending=False, method="first")
    return (ranks <= top_k).astype(float) / top_k


def open_to_open_returns(data: MarketData) -> pd.DataFrame:
    """Return from the open of each session to the open of the next."""
    return data.opens.shift(-1) / data.opens - 1.0


def run_backtest(scores: pd.DataFrame, data: MarketData, config: BacktestConfig) -> BacktestResult:
    scores = align_scores(scores, data)
    decided = target_weights(scores, config.top_k)

    # Weights decided at the close of T are held from the open of T+1.
    held = decided.shift(1).fillna(0.0)
    forward = open_to_open_returns(data)

    gross = (held * forward.fillna(0.0)).sum(axis=1)
    turnover = held.diff().abs().sum(axis=1)
    turnover.iloc[0] = held.iloc[0].abs().sum()
    net = gross - turnover * config.cost_bps / 10_000.0

    # The final session has no next open, so its return is unknown.
    keep = slice(0, len(net) - 1)
    return BacktestResult(
        returns=net.iloc[keep],
        gross_returns=gross.iloc[keep],
        turnover=turnover.iloc[keep],
        weights=held.iloc[keep],
    )


def rank_ic(scores: pd.DataFrame, data: MarketData) -> pd.Series:
    """Daily cross-sectional Spearman correlation between scores and what they earn.

    The score row for T is paired with the open-to-open return from T+1 to
    T+2, the return ``run_backtest`` credits to a position decided at T.
    Only tickers with both a score and a return count. Indexed by decision
    date; dates with fewer than two such tickers, or no spread in either
    ranking, are dropped.
    """
    aligned = align_scores(scores, data)
    earned = open_to_open_returns(data).shift(-1)
    both = aligned.notna() & earned.notna()
    score_ranks = aligned.where(both).rank(axis=1)
    return_ranks = earned.where(both).rank(axis=1)
    a = score_ranks.sub(score_ranks.mean(axis=1), axis=0)
    b = return_ranks.sub(return_ranks.mean(axis=1), axis=0)
    denominator = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    valid = (both.sum(axis=1) >= 2) & (denominator > 0)
    ic: pd.Series = (a * b).sum(axis=1)[valid] / denominator[valid]
    return ic.astype(float)


@dataclass(frozen=True)
class HoldingPeriod:
    """What one row of scores earned under the convention above.

    The scores for ``decided`` are traded at the open of ``entered`` (the next
    date in the data) and held to the open of ``exited`` (the date after that).
    ``turnover`` is measured against the weights held during ``decided``, so it
    matches the daily rebalancing in ``run_backtest``.
    """

    decided: pd.Timestamp
    entered: pd.Timestamp
    exited: pd.Timestamp
    weights: pd.Series  # non-zero weights held from entered to exited
    ticker_returns: pd.Series  # open-to-open return of each held ticker; NaN if unknown
    gross_return: float
    turnover: float
    net_return: float  # gross_return less turnover at config.cost_bps


def holding_periods(
    scores: pd.DataFrame, data: MarketData, config: BacktestConfig
) -> dict[pd.Timestamp, HoldingPeriod]:
    """One ``HoldingPeriod`` per score row whose holding period lies inside ``data``.

    Rows dated outside ``data``, rows with no score at all, and the last two
    dates of ``data`` (whose exit open is not in it) are left out. Every number
    comes from ``run_backtest`` on the full score frame.
    """
    result = run_backtest(scores, data, config)
    forward = open_to_open_returns(data)
    dates = data.dates
    periods: dict[pd.Timestamp, HoldingPeriod] = {}
    for decided in align_scores(scores, data).dropna(how="all").index:
        pos = dates.get_loc(decided)
        assert isinstance(pos, int)
        if pos + 2 >= len(dates):
            continue
        entered, exited = dates[pos + 1], dates[pos + 2]
        row = result.weights.iloc[pos + 1]
        held = row[row.to_numpy() != 0.0]
        periods[decided] = HoldingPeriod(
            decided=decided,
            entered=entered,
            exited=exited,
            weights=held,
            ticker_returns=forward.iloc[pos + 1].reindex(held.index),
            gross_return=float(result.gross_returns.loc[entered]),
            turnover=float(result.turnover.loc[entered]),
            net_return=float(result.returns.loc[entered]),
        )
    return periods
