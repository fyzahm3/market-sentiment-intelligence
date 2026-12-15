from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import pytest

from signal_audit.sentiment.base import (
    Prediction,
    PredictionFailure,
    PredictionResult,
    SentimentModel,
)
from signal_audit.sentiment.cache import DiskCachedModel, cache_file, text_sha256
from signal_audit.sentiment.chunking import ChunkedModel, chunk_text, combine_chunks


class WordScoreFixture:
    """TEST FIXTURE ONLY. Scores a text by its 'good' minus 'bad' words; 'refuse' fails."""

    name = "word_fixture"
    model_id = "test-fixture/words"
    training_cutoff: dt.date | None = dt.date(2019, 12, 31)
    cutoff_source: str | None = "test fixture"
    cost_usd = 0.0

    def __init__(self) -> None:
        self.seen: list[str] = []

    def estimate_cost_usd(self, texts: Sequence[str]) -> float:
        return 0.01 * len(texts)

    def predict(self, texts: Sequence[str]) -> list[PredictionResult]:
        self.seen.extend(texts)
        out: list[PredictionResult] = []
        for text in texts:
            words = text.lower().split()
            if "refuse" in words:
                out.append(PredictionFailure("refused"))
                continue
            raw = (words.count("good") - words.count("bad")) / max(1, len(words))
            label = "positive" if raw > 0 else "negative" if raw < 0 else "neutral"
            out.append(Prediction(label, raw))
        return out


def test_chunks_pack_whole_sentences_within_the_limit() -> None:
    text = "One two three. Four five six seven.\n\nEight nine. Ten."
    assert chunk_text(text, max_words=5) == [
        "One two three.",
        "Four five six seven.",
        "Eight nine. Ten.",
    ]
    assert chunk_text(text, max_words=100) == [
        "One two three. Four five six seven. Eight nine. Ten."
    ]


def test_a_long_sentence_is_cut_into_word_windows() -> None:
    words = [f"w{i}" for i in range(12)]
    chunks = chunk_text("Short one. " + " ".join(words) + ". Tail.", max_words=5)
    assert chunks[0] == "Short one."
    assert chunks[1:4] == [" ".join(words[0:5]), " ".join(words[5:10]), "w10 w11."]
    assert chunks[4] == "Tail."
    assert all(len(c.split()) <= 5 for c in chunks)


def test_chunking_keeps_every_word_in_order() -> None:
    text = " ".join(f"word{i}." if i % 7 == 6 else f"word{i}" for i in range(500))
    chunks = chunk_text(text, max_words=40)
    assert " ".join(chunks).split() == text.split()
    assert all(len(c.split()) <= 40 for c in chunks)


def test_empty_text_and_bad_limit() -> None:
    assert chunk_text("  \n\n ") == []
    with pytest.raises(ValueError):
        chunk_text("x", max_words=0)


def test_combine_chunks_averages_and_fails_on_any_failure() -> None:
    combined = combine_chunks([Prediction("positive", 0.6), Prediction("neutral", 0.0)])
    assert isinstance(combined, Prediction)
    assert combined.score == pytest.approx(0.3)
    assert combined.label == "positive"  # tie, first in LABELS order
    failed = combine_chunks([Prediction("positive", 0.6), PredictionFailure("refused")])
    assert isinstance(failed, PredictionFailure) and "1 of 2 chunks" in failed.reason
    assert isinstance(combine_chunks([]), PredictionFailure)


def test_chunked_model_scores_each_window_and_keeps_the_real_identity() -> None:
    inner = WordScoreFixture()
    model = ChunkedModel(inner, max_words=4)
    assert isinstance(model, SentimentModel)
    assert (model.name, model.model_id, model.training_cutoff) == (
        "word_fixture",
        "test-fixture/words",
        dt.date(2019, 12, 31),
    )
    results = model.predict(["good good bad x. good x x x.", "refuse this.", ""])
    assert inner.seen == ["good good bad x.", "good x x x.", "refuse this."]
    first = results[0]
    assert isinstance(first, Prediction) and first.score == pytest.approx((0.25 + 0.25) / 2)
    assert isinstance(results[1], PredictionFailure)
    assert isinstance(results[2], PredictionFailure)
    assert model.estimate_cost_usd(["a b c d e f"]) == pytest.approx(0.02)


def test_disk_cache_reuses_scores_across_instances(tmp_path: Path) -> None:
    first_inner = WordScoreFixture()
    first = DiskCachedModel(first_inner, tmp_path)
    assert [r for r in first.predict(["good day", "bad day", "good day", "refuse"])]
    assert first_inner.seen == ["good day", "bad day", "refuse"]
    assert (first.hits, first.misses) == (0, 3)

    second_inner = WordScoreFixture()
    second = DiskCachedModel(second_inner, tmp_path)
    results = second.predict(["bad day", "good day", "refuse", "new good"])
    assert second_inner.seen == ["refuse", "new good"]  # failures are retried, never cached
    assert isinstance(results[0], Prediction) and results[0].score == pytest.approx(-0.5)
    assert isinstance(results[2], PredictionFailure)
    assert second.training_cutoff == dt.date(2019, 12, 31)
    assert second.estimate_cost_usd(["good day", "unseen"]) == pytest.approx(0.01)


def test_disk_cache_is_keyed_by_model_id_and_rejects_bad_lines(tmp_path: Path) -> None:
    DiskCachedModel(WordScoreFixture(), tmp_path).predict(["good"])
    path = cache_file(tmp_path, "test-fixture/words")
    assert path.name == "test-fixture_words.jsonl"
    assert text_sha256("good") in path.read_text(encoding="utf-8")

    other = WordScoreFixture()
    other.model_id = "test-fixture/other"
    DiskCachedModel(other, tmp_path).predict(["good"])
    assert other.seen == ["good"]  # a different model id does not reuse the score

    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad cache line"):
        DiskCachedModel(WordScoreFixture(), tmp_path)
