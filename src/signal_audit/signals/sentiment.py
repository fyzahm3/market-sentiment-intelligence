"""Average document sentiment per ticker per session."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from signal_audit.data.market import MarketData
from signal_audit.sentiment.base import Prediction, PredictionResult, SentimentModel
from signal_audit.sentiment.chunking import DEFAULT_MAX_WORDS, ChunkedModel
from signal_audit.signals.text import daily_text_scores, document_positions


@dataclass(frozen=True)
class SentimentStats:
    """What the last ``compute`` call did with the documents it was given."""

    documents: int
    excluded_before_cutoff: int
    failed: int
    scored: int


class SentimentSignal:
    """Mean sentiment score of the documents that became known in each session.

    A document counts toward the first session whose close is at or after its
    ``knowledge_time`` (the same rule as ``document_counts``), so a document
    that arrives after the close counts toward the next session. Cells with
    fewer than ``min_docs`` scored documents are NaN. ``carry_sessions`` and
    ``halflife`` let documents keep counting, with decaying weight, for that
    many later sessions (see ``signals.text.daily_text_scores``).

    Model-cutoff guard: when the model declares a ``training_cutoff``,
    documents whose ``event_time`` falls on or before that date (UTC) are not
    scored, since they may be in the model's training data. The count is in
    ``last_stats.excluded_before_cutoff``.

    Each distinct text is classified once and cached, so predictions do not
    depend on which other documents are in the dataset. Documents the model
    fails on are left out of the average and counted in ``last_stats.failed``.
    """

    def __init__(
        self,
        model: SentimentModel,
        min_docs: int = 1,
        name: str | None = None,
        text_column: str = "text",
        carry_sessions: int = 0,
        halflife: float = 1.0,
    ) -> None:
        if min_docs < 1:
            raise ValueError("min_docs must be at least 1")
        if carry_sessions < 0:
            raise ValueError("carry_sessions cannot be negative")
        if halflife <= 0:
            raise ValueError("halflife must be positive")
        self.model = model
        self.min_docs = min_docs
        self.carry_sessions = carry_sessions
        self.halflife = halflife
        self._name = name or f"sentiment_{model.name}"
        self.text_column = text_column
        self._cache: dict[str, PredictionResult] = {}
        self.last_stats: SentimentStats | None = None

    @property
    def name(self) -> str:
        return self._name

    def _predict(self, texts: list[str]) -> list[PredictionResult]:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            results = self.model.predict(missing)
            if len(results) != len(missing):
                raise RuntimeError(
                    f"{self.model.name} returned {len(results)} results for {len(missing)} texts"
                )
            self._cache.update(zip(missing, results, strict=True))
        return [self._cache[t] for t in texts]

    def compute(self, data: MarketData) -> pd.DataFrame:
        empty = pd.DataFrame(np.nan, index=data.dates, columns=data.tickers)
        if data.documents is None or len(data.documents) == 0:
            self.last_stats = SentimentStats(0, 0, 0, 0)
            return empty

        frame = data.documents.frame
        if self.text_column not in frame.columns:
            raise ValueError(
                f"documents have no {self.text_column!r} column; a sentiment signal needs text"
            )
        n_documents = len(frame)

        excluded = 0
        cutoff = self.model.training_cutoff
        if cutoff is not None:
            first_unseen = pd.Timestamp(cutoff + dt.timedelta(days=1), tz="UTC")
            before = frame["event_time"] < first_unseen
            excluded = int(before.sum())
            frame = frame[~before]

        position = document_positions(frame, data.dates, "knowledge_time")
        keep = (position < len(data.dates)) & frame["ticker"].isin(data.tickers).to_numpy()
        frame = frame[keep]

        results = self._predict([str(t) for t in frame[self.text_column]])
        scored = np.array([isinstance(r, Prediction) for r in results], dtype=bool)
        values = [r.score if isinstance(r, Prediction) else np.nan for r in results]
        frame = frame.assign(value=values)[scored]
        self.last_stats = SentimentStats(
            documents=n_documents,
            excluded_before_cutoff=excluded,
            failed=int((~scored).sum()),
            scored=int(scored.sum()),
        )
        if frame.empty:
            return empty
        return daily_text_scores(
            frame,
            data.dates,
            data.tickers,
            value_column="value",
            carry_sessions=self.carry_sessions,
            halflife=self.halflife,
            min_docs=self.min_docs,
        )


class EdgarSentimentSignal(SentimentSignal):
    """Sentiment of SEC 8-K filings, each scored in chunks and averaged.

    The documents are EDGAR filings loaded by
    ``data.adapters.edgar.load_edgar_documents`` (``knowledge_time`` is the
    acceptance time). Each filing is split by ``sentiment.chunking.chunk_text``
    into windows the model can read whole, and its score is the mean over
    windows. Everything else, including the training-cutoff guard and the
    model-cutoff check on the report card, is ``SentimentSignal``'s.

    ``model`` is the real model (FinBERT by default in the CLI), optionally
    wrapped in ``sentiment.cache.DiskCachedModel`` so reruns do not re-score.
    """

    def __init__(
        self,
        model: SentimentModel,
        *,
        max_words: int = DEFAULT_MAX_WORDS,
        min_docs: int = 1,
        carry_sessions: int = 0,
        halflife: float = 1.0,
        name: str | None = None,
    ) -> None:
        super().__init__(
            ChunkedModel(model, max_words=max_words),
            min_docs=min_docs,
            name=name or f"edgar_sentiment_{model.name}",
            text_column="text",
            carry_sessions=carry_sessions,
            halflife=halflife,
        )
