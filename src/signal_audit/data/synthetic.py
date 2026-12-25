"""Seeded synthetic market data for demos and tests.

The generator plants a known, tradable effect so the audit can be checked
against ground truth: a persistent latent "attention" factor per ticker drives
both the number of documents on day T and the open-to-open return earned by a
position entered at the open of T+1. A signal that counts documents honestly
therefore has a real edge. Because the factor is persistent, prices trend
slightly, so momentum has a weak indirect edge. Random scores have none.

Some documents arrive late (their ``knowledge_time`` is days after their
``event_time``), which is what makes event-time bucketing a detectable leak.

Each document is also treated as a post with engagement (a score such as
Reddit upvotes), stored as point-in-time snapshots. The first snapshot is
taken at the document's own ``knowledge_time``; later ones at 1 h, 6 h, 36 h
and 7 days after ``event_time`` (ages earlier than the first snapshot are
skipped). The score of a snapshot taken ``a`` hours after posting is::

    score(a) = base * (1 - exp(-a / tau)) * exp(gamma * R(a))

``base`` is a lognormal draw per post (log-mean 3, log-sd 1), ``tau`` is the
growth time scale (6 h by default) and ``R(a)`` is the ticker's log
open-to-open return over the sessions that have fully completed after the
post's session: from the open of the next session to the latest open at or
before the snapshot. So engagement partly reacts to later price moves, as
real engagement does. The default ``gamma`` of 30 makes the week-old archive
value carry a strong, tradable echo of the returns that follow the decision,
which is the look-ahead that ``leak_archived_engagement`` exploits. Snapshots
visible by the close of the post's session have ``R = 0``, since no
open-to-open return after that session has completed yet.

Engagement is drawn from its own generator, ``default_rng([seed, 1])``, so
turning it on or off leaves prices and documents unchanged.

Each document also has a ``sentiment`` in (-1, 1): ``tanh(latent + e)`` with
``e ~ N(0, 1)`` for its ticker and session, drawn from ``default_rng([seed, 2])``
so adding it changed no other draw. A document known by the close of its own
session is therefore mildly informative.

``synthetic_text_market`` builds a separate market for end-to-end tests of
text signals: documents with text whose tone predicts the next session's
return, some published after the close (see its docstring).

``factor_market`` builds a different, price-only market for the power study:
the close of each session reveals a factor that predicts the return a position
decided at that close earns. See ``FactorMarketParams``.

This data says nothing about real markets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from signal_audit.data.market import MarketData
from signal_audit.data.pit import PointInTimeStore
from signal_audit.sessions import assign_sessions, session_closes_utc, session_opens_utc

DEFAULT_TICKERS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH")
SNAPSHOT_AGES = tuple(pd.Timedelta(hours=h) for h in (1, 6, 36, 7 * 24))


def synthetic_market(
    n_days: int = 750,
    tickers: tuple[str, ...] = DEFAULT_TICKERS,
    seed: int = 7,
    start: str = "2021-01-04",
    beta: float = 0.003,
    noise: float = 0.015,
    persistence: float = 0.9,
    docs_per_day: float = 6.0,
    late_fraction: float = 0.2,
    engagement: bool = True,
    engagement_gamma: float = 30.0,
    engagement_tau_hours: float = 6.0,
) -> MarketData:
    """Build a synthetic market with a planted attention effect.

    ``beta`` is the daily return per unit of the latent factor; set it to 0 for
    a market with no exploitable structure at all. ``engagement`` adds
    engagement snapshots for every document; ``engagement_gamma`` sets how
    strongly they react to later returns (see the module docstring).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    n_tickers = len(tickers)

    # Persistent latent factor (AR(1), unit variance).
    shocks = rng.standard_normal((n_days, n_tickers))
    latent = np.empty_like(shocks)
    latent[0] = shocks[0]
    scale = np.sqrt(1.0 - persistence**2)
    for t in range(1, n_days):
        latent[t] = persistence * latent[t - 1] + scale * shocks[t]

    # open_to_open[t] is the return from the open of t to the open of t+1.
    # A decision at the close of t is filled at the open of t+1 and earns
    # open_to_open[t+1], so that is where latent[t] shows up.
    open_to_open = rng.normal(0.0, noise, (n_days, n_tickers))
    open_to_open[1:] += beta * latent[:-1]

    growth = np.vstack([np.ones((1, n_tickers)), 1.0 + open_to_open[:-1]])
    opens = 100.0 * np.cumprod(growth, axis=0)
    closes = opens * (1.0 + rng.normal(0.0, noise * 0.6, (n_days, n_tickers)))

    documents = _synthetic_documents(
        rng,
        dates,
        tickers,
        latent,
        docs_per_day,
        late_fraction,
        tone_rng=np.random.default_rng([seed, 2]),
    )
    snapshots = None
    if engagement:
        snapshots = _synthetic_engagement(
            np.random.default_rng([seed, 1]),
            documents,
            dates,
            pd.DataFrame(opens, index=dates, columns=list(tickers)),
            gamma=engagement_gamma,
            tau_hours=engagement_tau_hours,
        )
    return MarketData(
        opens=pd.DataFrame(opens, index=dates, columns=list(tickers)),
        closes=pd.DataFrame(closes, index=dates, columns=list(tickers)),
        documents=documents,
        engagement=snapshots,
    )


def _synthetic_documents(
    rng: np.random.Generator,
    dates: pd.DatetimeIndex,
    tickers: tuple[str, ...],
    latent: np.ndarray,
    docs_per_day: float,
    late_fraction: float,
    tone_rng: np.random.Generator,
) -> PointInTimeStore:
    counts = rng.poisson(docs_per_day * np.exp(0.5 * latent))
    day_idx, ticker_idx = np.nonzero(counts)
    repeats = counts[day_idx, ticker_idx]
    day_idx = np.repeat(day_idx, repeats)
    ticker_idx = np.repeat(ticker_idx, repeats)
    n_docs = len(day_idx)

    # Posted during the session, comfortably before the close.
    opens_utc = session_opens_utc(dates)
    offset_s = rng.uniform(0, 6 * 3600, n_docs)
    event_time = opens_utc[day_idx] + pd.to_timedelta(offset_s, unit="s")

    # Most documents are seen within minutes; some only arrive days later.
    late = rng.random(n_docs) < late_fraction
    delay_s = np.where(
        late, rng.uniform(1 * 86400, 3 * 86400, n_docs), rng.uniform(0, 20 * 60, n_docs)
    )
    knowledge_time = event_time + pd.to_timedelta(delay_s, unit="s")

    frame = pd.DataFrame(
        {
            "ticker": np.asarray(tickers, dtype=object)[ticker_idx],
            "event_time": event_time,
            "knowledge_time": knowledge_time,
            "post_id": [f"syn{i:07d}" for i in range(n_docs)],
            "sentiment": np.tanh(latent[day_idx, ticker_idx] + tone_rng.standard_normal(n_docs)),
        }
    )
    return PointInTimeStore(frame)


def synthetic_text_market(
    n_days: int = 500,
    tickers: tuple[str, ...] = DEFAULT_TICKERS,
    seed: int = 3,
    start: str = "2021-01-04",
    beta: float = 0.008,
    noise: float = 0.01,
    informative: bool = True,
    docs_per_day: float = 2.0,
    after_close_fraction: float = 0.3,
    late_fraction: float = 0.1,
) -> MarketData:
    """A market whose documents carry text with a tone, for end-to-end tests.

    Each session ``t`` and ticker has news ``n[t] ~ N(0, 1)``, independent
    across days and tickers. The open-to-open return a position decided at
    the close of ``t`` earns (``open_to_open[t + 1]``) includes ``beta * n[t]``.

    Documents per ticker and session are Poisson(``docs_per_day``). A share
    ``after_close_fraction`` is published 10 minutes to 4 hours after that
    session's close, the rest during the session (up to 6 hours after the open).
    A share ``late_fraction`` of all documents becomes known 1 to 3 days after
    publication; the rest are known when published. Each document's text is
    ``"synthetic filing <id>: tone <x>"`` with ``x = tanh(n[t] + 0.5 * e)``
    when ``informative``, or ``tanh(z)`` with ``z`` independent of ``n`` when
    not. Prices, times and the noise draws are the same either way.

    So an honest signal that reads the tone of documents known by each close
    trades the in-session ones on time and earns ``beta * n[t]``. After-close
    and late documents reach it only after their effect has passed.

    ``documents`` has ``ticker``, ``event_time``, ``knowledge_time``, ``text``
    and ``doc_id``. This data says nothing about real markets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    n_tickers = len(tickers)

    news = rng.standard_normal((n_days, n_tickers))
    open_to_open = rng.normal(0.0, noise, (n_days, n_tickers))
    open_to_open[1:] += beta * news[:-1]
    growth = np.vstack([np.ones((1, n_tickers)), 1.0 + open_to_open[:-1]])
    opens = 100.0 * np.cumprod(growth, axis=0)
    closes = opens * (1.0 + rng.normal(0.0, noise * 0.6, (n_days, n_tickers)))

    counts = rng.poisson(docs_per_day, (n_days, n_tickers))
    day_idx, ticker_idx = np.nonzero(counts)
    repeats = counts[day_idx, ticker_idx]
    day_idx = np.repeat(day_idx, repeats)
    ticker_idx = np.repeat(ticker_idx, repeats)
    n_docs = len(day_idx)

    after = rng.random(n_docs) < after_close_fraction
    in_session = session_opens_utc(dates)[day_idx] + pd.to_timedelta(
        rng.uniform(0, 6 * 3600, n_docs), unit="s"
    )
    after_close = session_closes_utc(dates)[day_idx] + pd.to_timedelta(
        rng.uniform(600, 4 * 3600, n_docs), unit="s"
    )
    event_time = pd.DatetimeIndex(np.where(after, after_close, in_session))
    late = rng.random(n_docs) < late_fraction
    delay = pd.to_timedelta(np.where(late, rng.uniform(86400, 3 * 86400, n_docs), 0.0), unit="s")
    knowledge_time = event_time + delay

    informed = np.tanh(news[day_idx, ticker_idx] + 0.5 * rng.standard_normal(n_docs))
    uninformed = np.tanh(rng.standard_normal(n_docs))
    tone = informed if informative else uninformed
    frame = pd.DataFrame(
        {
            "ticker": np.asarray(tickers, dtype=object)[ticker_idx],
            "event_time": pd.to_datetime(event_time, utc=True),
            "knowledge_time": pd.to_datetime(knowledge_time, utc=True),
            "text": [f"synthetic filing {i}: tone {x:+.4f}" for i, x in enumerate(tone)],
            "doc_id": [f"doc{i:07d}" for i in range(n_docs)],
        }
    )
    return MarketData(
        opens=pd.DataFrame(opens, index=dates, columns=list(tickers)),
        closes=pd.DataFrame(closes, index=dates, columns=list(tickers)),
        documents=PointInTimeStore(frame),
    )


def _synthetic_engagement(
    rng: np.random.Generator,
    documents: PointInTimeStore,
    dates: pd.DatetimeIndex,
    opens: pd.DataFrame,
    gamma: float,
    tau_hours: float,
) -> PointInTimeStore:
    """Engagement snapshots for every document, following the module docstring."""
    posts = documents.frame
    n_posts = len(posts)
    n_days = len(dates)
    base = rng.lognormal(mean=3.0, sigma=1.0, size=n_posts)

    event = pd.DatetimeIndex(posts["event_time"]).as_unit("ns").asi8
    first = pd.DatetimeIndex(posts["knowledge_time"]).as_unit("ns").asi8
    later = [event + age.value for age in SNAPSHOT_AGES]
    times = np.column_stack([first, *later])
    keep = np.column_stack([np.ones(n_posts, dtype=bool), *(t > first for t in later)])
    post_idx = np.nonzero(keep)[0]
    snap_ns = times[keep]

    # R: log open-to-open return from the open after the post's session to the
    # latest open at or before the snapshot (0 if no such session has completed).
    session = np.minimum(assign_sessions(posts["event_time"], dates), n_days - 1)[post_idx]
    column = opens.columns.get_indexer(pd.Index(posts["ticker"]))[post_idx]
    start = np.minimum(session + 1, n_days - 1)
    opens_ns = session_opens_utc(dates).as_unit("ns").asi8
    latest = np.searchsorted(opens_ns, snap_ns, side="right") - 1
    end = np.maximum(latest, start)
    log_open = np.log(opens.to_numpy())
    realised = log_open[end, column] - log_open[start, column]

    age_hours = (snap_ns - event[post_idx]) / 3.6e12
    score = base[post_idx] * -np.expm1(-age_hours / tau_hours) * np.exp(gamma * realised)

    frame = pd.DataFrame(
        {
            "ticker": posts["ticker"].to_numpy()[post_idx],
            "event_time": pd.DatetimeIndex(posts["event_time"])[post_idx],
            "knowledge_time": pd.to_datetime(snap_ns, utc=True),
            "post_id": posts["post_id"].to_numpy()[post_idx],
            "score": score,
        }
    )
    return PointInTimeStore(frame)


# --- Planted-edge factor market (power study) -------------------------------


class FactorMarketParams(BaseModel):
    """Shape of the synthetic market used by the power study.

    Daily open-to-open return of ticker ``i`` from the open of ``t`` to the
    open of ``t+1``::

        r[t, i] = beta_i * m[t] + e[t, i] + edge * x[t-1, i]
        m[t]    = market_drift + market_vol * z[t]
        e[t, i] = idio_vol * eps[t, i]
        edge    = idio_vol * planted_ic / sqrt(1 - planted_ic**2)

    ``x`` is a per-ticker factor: AR(1) with ``persistence`` and unit variance,
    independent across tickers. ``x[t]`` is revealed by the close of ``t``:
    ``close[t] = open[t] * exp(reveal_scale * x[t])``, so the open-to-close
    log move of session ``t`` is ``reveal_scale * x[t]`` exactly. A position
    decided at that close is entered at the open of ``t+1`` and earns
    ``r[t+1]``, which is where ``x[t]`` shows up.

    ``planted_ic`` is the cross-sectional Pearson correlation between ``x[t]``
    and the idiosyncratic part of ``r[t+1]`` (``e + edge * x``). Beta
    dispersion and rank correlation make the realised Spearman IC slightly
    smaller; the power study measures it rather than assuming it.

    Defaults: market factor 1% a day with a drift of 3 bp a day (an equity-like
    premium, Sharpe near 0.48 for the factor alone), idiosyncratic 0.8% a day,
    betas uniform on [0.8, 1.2]. That gives each ticker roughly 1.3% daily vol
    and pairwise correlation near 0.6, in the range of US sector ETFs. A
    persistence of 0.95 matches the day-to-day autocorrelation of a 20-session
    trailing-return score (19 of its 20 returns are shared), so turnover and
    cost drag are of the same order as the momentum signal's. Returns are
    Gaussian: no fat tails, volatility clustering or regime changes.
    """

    market_vol: float = 0.01
    market_drift: float = 0.0003
    idio_vol: float = 0.008
    beta_low: float = 0.8
    beta_high: float = 1.2
    persistence: float = Field(default=0.95, ge=0.0, lt=1.0)
    reveal_scale: float = 0.005
    start: str = "2000-01-03"


def factor_market(
    n_days: int,
    n_tickers: int,
    *,
    planted_ic: float,
    seed: int,
    params: FactorMarketParams | None = None,
) -> MarketData:
    """A market where the close of T reveals a factor that predicts the return a position earns.

    Every random draw comes from ``default_rng(seed)`` in a fixed order that
    does not depend on ``planted_ic``, so the same seed with different
    strengths gives the same market noise and factor (common random numbers).
    """
    if not 0.0 <= planted_ic < 1.0:
        raise ValueError("planted_ic must be in [0, 1)")
    if n_days < 3 or n_tickers < 2:
        raise ValueError("need at least 3 days and 2 tickers")
    p = params or FactorMarketParams()
    rng = np.random.default_rng(seed)

    betas = rng.uniform(p.beta_low, p.beta_high, n_tickers)
    market = p.market_drift + p.market_vol * rng.standard_normal(n_days)
    idio = p.idio_vol * rng.standard_normal((n_days, n_tickers))
    shocks = rng.standard_normal((n_days, n_tickers))

    factor = np.empty_like(shocks)
    factor[0] = shocks[0]
    scale = np.sqrt(1.0 - p.persistence**2)
    for t in range(1, n_days):
        factor[t] = p.persistence * factor[t - 1] + scale * shocks[t]

    edge = p.idio_vol * planted_ic / np.sqrt(1.0 - planted_ic**2)
    # open_to_open[t] runs from the open of t to the open of t+1; x[t-1] lands in it.
    open_to_open = market[:, None] * betas[None, :] + idio
    open_to_open[1:] += edge * factor[:-1]

    growth = np.vstack([np.ones((1, n_tickers)), 1.0 + open_to_open[:-1]])
    opens = 100.0 * np.cumprod(growth, axis=0)
    closes = opens * np.exp(p.reveal_scale * factor)

    dates = pd.bdate_range(p.start, periods=n_days)
    width = max(3, len(str(n_tickers - 1)))
    tickers = [f"S{i:0{width}d}" for i in range(n_tickers)]
    return MarketData(
        opens=pd.DataFrame(opens, index=dates, columns=tickers),
        closes=pd.DataFrame(closes, index=dates, columns=tickers),
    )
