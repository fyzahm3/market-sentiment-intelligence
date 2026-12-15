"""Scoring long documents with a model that reads a few hundred tokens at a time.

FinBERT reads at most 512 word-piece tokens and truncates the rest, so a long
8-K would be judged on its first page only. ``chunk_text`` splits a document
into windows of whole sentences, each at most ``max_words`` words (a sentence
longer than that is cut into word windows), and ``ChunkedModel`` scores every
window and averages. 300 words stays under 512 tokens for ordinary English
prose (about 1.3 tokens per word); the backend still truncates as a backstop.
"""

from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from collections.abc import Sequence

from signal_audit.sentiment.base import (
    LABELS,
    Label,
    Prediction,
    PredictionFailure,
    PredictionResult,
    SentimentModel,
)

DEFAULT_MAX_WORDS = 300
_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str) -> list[list[str]]:
    out: list[list[str]] = []
    for paragraph in _PARAGRAPH.split(text):
        for sentence in _SENTENCE.split(paragraph.strip()):
            words = sentence.split()
            if words:
                out.append(words)
    return out


def chunk_text(text: str, max_words: int = DEFAULT_MAX_WORDS) -> list[str]:
    """Split ``text`` into chunks of at most ``max_words`` words, in order.

    Sentences (split after ``.``, ``!`` or ``?`` and at blank lines) are packed
    greedily into a chunk until the next one would not fit. A sentence longer
    than ``max_words`` is cut into consecutive word windows. Whitespace inside
    a chunk is normalised to single spaces. Empty text gives no chunks.
    """
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    chunks: list[str] = []
    current: list[str] = []
    for words in _sentences(text):
        if len(words) > max_words:
            if current:
                chunks.append(" ".join(current))
                current = []
            for i in range(0, len(words), max_words):
                chunks.append(" ".join(words[i : i + max_words]))
            continue
        if len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = []
        current.extend(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def combine_chunks(results: Sequence[PredictionResult]) -> PredictionResult:
    """One document's result from its chunks' results.

    The score is the unweighted mean of the chunk scores; the label is the most
    common chunk label (ties go to the first in ``LABELS``). If any chunk failed
    the document fails, so a partial reading is never passed off as a whole one.
    """
    if not results:
        return PredictionFailure("empty text: no chunks to score")
    failures = [r for r in results if isinstance(r, PredictionFailure)]
    if failures:
        return PredictionFailure(
            f"{len(failures)} of {len(results)} chunks failed; first: {failures[0].reason}"
        )
    predictions = [r for r in results if isinstance(r, Prediction)]
    score = sum(p.score for p in predictions) / len(predictions)
    votes = Counter(p.label for p in predictions)
    label: Label = max(LABELS, key=lambda lab: (votes[lab], -LABELS.index(lab)))
    return Prediction(label=label, score=min(1.0, max(-1.0, score)))


class ChunkedModel:
    """Wraps a model so each text is scored in chunks and averaged.

    Name, model id, training cutoff and cost are the wrapped model's, so the
    report card and the model-cutoff check describe the real model.
    """

    def __init__(self, model: SentimentModel, max_words: int = DEFAULT_MAX_WORDS) -> None:
        if max_words < 1:
            raise ValueError("max_words must be at least 1")
        self.inner = model
        self.max_words = max_words

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def model_id(self) -> str:
        return self.inner.model_id

    @property
    def training_cutoff(self) -> dt.date | None:
        return self.inner.training_cutoff

    @property
    def cutoff_source(self) -> str | None:
        return self.inner.cutoff_source

    @property
    def cost_usd(self) -> float:
        return self.inner.cost_usd

    def estimate_cost_usd(self, texts: Sequence[str]) -> float:
        return self.inner.estimate_cost_usd(
            [chunk for text in texts for chunk in chunk_text(text, self.max_words)]
        )

    def predict(self, texts: Sequence[str]) -> list[PredictionResult]:
        chunked = [chunk_text(text, self.max_words) for text in texts]
        flat = [chunk for chunks in chunked for chunk in chunks]
        results = self.inner.predict(flat) if flat else []
        if len(results) != len(flat):
            raise RuntimeError(
                f"{self.inner.name} returned {len(results)} results for {len(flat)} chunks"
            )
        out: list[PredictionResult] = []
        start = 0
        for chunks in chunked:
            out.append(combine_chunks(results[start : start + len(chunks)]))
            start += len(chunks)
        return out
