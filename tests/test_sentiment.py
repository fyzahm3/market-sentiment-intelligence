"""Sentiment models, the sentiment signal, the cutoff check and the eval harness.

No real model runs here. ``KeywordFixtureModel`` and ``FakeAnthropic`` are
test fixtures defined in this file only.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from signal_audit import cli
from signal_audit.audit.cutoff import model_cutoff_check
from signal_audit.audit.leakage import truncation_test
from signal_audit.audit.report import AuditReport, ModelCutoffSummary
from signal_audit.audit.runner import MODEL_MEMORY_NOT_RUN, audit_signal
from signal_audit.cli import app
from signal_audit.data.market import MarketData
from signal_audit.data.pit import PointInTimeStore
from signal_audit.sentiment.base import (
    ModelUnavailable,
    Prediction,
    PredictionFailure,
    PredictionResult,
    SentimentModel,
)
from signal_audit.sentiment.claude import (
    MAX_TOKENS,
    MODEL_CARDS,
    SYSTEM_PROMPT,
    ClaudeModel,
    SentimentOutput,
    estimate_cost_usd,
    result_from_response,
)
from signal_audit.sentiment.eval import FAILED, evaluate
from signal_audit.sentiment.finbert import (
    CUTOFF_SOURCES,
    FINBERT_MODEL_ID,
    FinBertModel,
    prediction_from_scores,
)
from signal_audit.sentiment.labelled import LabelledDoc, load_labelled, sample_docs
from signal_audit.sessions import session_close_utc, sessions_between
from signal_audit.signals.examples import MomentumSignal
from signal_audit.signals.sentiment import SentimentSignal

runner = CliRunner()
UTC = dt.UTC

# Text -> score for the fixture model. "refuse" texts fail.
SCORES = {
    "beats estimates": 1.0,
    "raises guidance": 0.6,
    "flat quarter": 0.0,
    "misses estimates": -1.0,
    "cuts dividend": -0.6,
}


class KeywordFixtureModel:
    """TEST FIXTURE ONLY. Deterministic lookup from text to score; never a real model."""

    name = "keyword_fixture"
    model_id = "test-fixture/keyword"
    cutoff_source: str | None = "test fixture"

    def __init__(self, training_cutoff: dt.date | None = None, price_per_doc: float = 0.0) -> None:
        self.training_cutoff = training_cutoff
        self.price_per_doc = price_per_doc
        self.calls: list[list[str]] = []
        self.cost_usd = 0.0

    def estimate_cost_usd(self, texts: Sequence[str]) -> float:
        return self.price_per_doc * len(texts)

    def predict(self, texts: Sequence[str]) -> list[PredictionResult]:
        self.calls.append(list(texts))
        self.cost_usd += self.price_per_doc * len(texts)
        out: list[PredictionResult] = []
        for text in texts:
            if text.startswith("refuse"):
                out.append(PredictionFailure("refused (category: test)"))
                continue
            score = SCORES[text]
            label = "positive" if score > 0 else "negative" if score < 0 else "neutral"
            out.append(Prediction(label=label, score=score))
        return out


def test_fixture_satisfies_the_protocol() -> None:
    assert isinstance(KeywordFixtureModel(), SentimentModel)


# --- SentimentSignal ------------------------------------------------------------------

DATES = sessions_between(dt.date(2024, 1, 2), dt.date(2024, 1, 8))  # Jan 2, 3, 4, 5, 8


def _prices(tickers: tuple[str, ...] = ("A", "B")) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(100.0, index=DATES, columns=list(tickers))
    return frame, frame.copy()


def _docs(rows: list[tuple[str, pd.Timestamp, pd.Timestamp, str]]) -> PointInTimeStore:
    return PointInTimeStore(
        pd.DataFrame(
            {
                "ticker": [r[0] for r in rows],
                "event_time": pd.DatetimeIndex([r[1] for r in rows]),
                "knowledge_time": pd.DatetimeIndex([r[2] for r in rows]),
                "text": [r[3] for r in rows],
                "post_id": [f"p{i}" for i in range(len(rows))],
            }
        )
    )


def _market(rows: list[tuple[str, pd.Timestamp, pd.Timestamp, str]]) -> MarketData:
    opens, closes = _prices()
    return MarketData(opens=opens, closes=closes, documents=_docs(rows))


def _at(day: int, hour: int, minute: int = 0) -> pd.Timestamp:
    return pd.Timestamp(2024, 1, day, hour, minute, tz="UTC")


def test_signal_averages_by_knowledge_session() -> None:
    close = session_close_utc(DATES[0])  # 21:00 UTC in January
    assert close == _at(2, 21)
    data = _market(
        [
            ("A", _at(2, 15), _at(2, 15, 5), "beats estimates"),
            ("A", _at(2, 16), _at(2, 16, 1), "flat quarter"),
            # Known after the close: belongs to the next session.
            ("A", _at(2, 20), _at(2, 21, 30), "misses estimates"),
            ("B", _at(3, 14), _at(3, 14), "cuts dividend"),
        ]
    )
    scores = SentimentSignal(KeywordFixtureModel()).compute(data)
    assert scores.loc[DATES[0], "A"] == pytest.approx(0.5)
    assert scores.loc[DATES[1], "A"] == pytest.approx(-1.0)
    assert scores.loc[DATES[1], "B"] == pytest.approx(-0.6)
    assert np.isnan(scores.loc[DATES[0], "B"])
    assert scores.loc[DATES[2:]].isna().all().all()


def test_signal_document_exactly_at_close_counts_that_session() -> None:
    data = _market([("A", _at(2, 20), _at(2, 21), "beats estimates")])
    scores = SentimentSignal(KeywordFixtureModel()).compute(data)
    assert scores.loc[DATES[0], "A"] == pytest.approx(1.0)


def test_signal_min_docs_leaves_thin_cells_empty() -> None:
    data = _market(
        [
            ("A", _at(2, 15), _at(2, 15), "beats estimates"),
            ("A", _at(2, 16), _at(2, 16), "raises guidance"),
            ("B", _at(2, 16), _at(2, 16), "cuts dividend"),
        ]
    )
    scores = SentimentSignal(KeywordFixtureModel(), min_docs=2).compute(data)
    assert scores.loc[DATES[0], "A"] == pytest.approx(0.8)
    assert np.isnan(scores.loc[DATES[0], "B"])


def test_signal_cutoff_guard_excludes_documents_up_to_the_cutoff() -> None:
    data = _market(
        [
            ("A", _at(2, 15), _at(2, 15), "beats estimates"),  # on the cutoff date
            ("A", _at(3, 15), _at(3, 15), "misses estimates"),  # after
            # Event on the cutoff date, known later: still excluded (event_time decides).
            ("B", _at(2, 23), _at(3, 14), "raises guidance"),
        ]
    )
    model = KeywordFixtureModel(training_cutoff=dt.date(2024, 1, 2))
    signal = SentimentSignal(model)
    scores = signal.compute(data)
    assert signal.last_stats is not None
    assert signal.last_stats.excluded_before_cutoff == 2
    assert signal.last_stats.scored == 1
    assert np.isnan(scores.loc[DATES[0], "A"])
    assert scores.loc[DATES[1], "A"] == pytest.approx(-1.0)
    assert np.isnan(scores.loc[DATES[1], "B"])
    assert all("beats estimates" not in call for call in model.calls)


def test_signal_counts_failures_and_leaves_them_out() -> None:
    data = _market(
        [
            ("A", _at(2, 15), _at(2, 15), "refuse this"),
            ("A", _at(2, 16), _at(2, 16), "raises guidance"),
            ("B", _at(2, 16), _at(2, 16), "refuse that"),
        ]
    )
    signal = SentimentSignal(KeywordFixtureModel())
    scores = signal.compute(data)
    assert signal.last_stats is not None
    assert signal.last_stats.failed == 2
    assert signal.last_stats.scored == 1
    assert scores.loc[DATES[0], "A"] == pytest.approx(0.6)
    assert np.isnan(scores.loc[DATES[0], "B"])


def test_signal_classifies_each_text_once() -> None:
    data = _market(
        [
            ("A", _at(2, 15), _at(2, 15), "beats estimates"),
            ("B", _at(2, 15), _at(2, 15), "beats estimates"),
            ("A", _at(3, 15), _at(3, 15), "flat quarter"),
        ]
    )
    model = KeywordFixtureModel()
    signal = SentimentSignal(model)
    signal.compute(data)
    signal.compute(data.truncate(DATES[0]))
    assert model.calls == [["beats estimates", "flat quarter"]]


def test_signal_without_documents_is_all_nan() -> None:
    opens, closes = _prices()
    scores = SentimentSignal(KeywordFixtureModel()).compute(MarketData(opens, closes))
    assert scores.isna().all().all()


def test_signal_needs_a_text_column(market: MarketData) -> None:
    with pytest.raises(ValueError, match="no 'text' column"):
        SentimentSignal(KeywordFixtureModel()).compute(market)


def test_signal_name_and_min_docs() -> None:
    assert SentimentSignal(KeywordFixtureModel()).name == "sentiment_keyword_fixture"
    assert SentimentSignal(KeywordFixtureModel(), name="x").name == "x"
    with pytest.raises(ValueError, match="min_docs"):
        SentimentSignal(KeywordFixtureModel(), min_docs=0)


def _with_text(market: MarketData) -> MarketData:
    """The synthetic market with a fixed fixture text on every document."""
    assert market.documents is not None
    frame = market.documents.frame
    phrases = np.array(sorted(SCORES))
    rng = np.random.default_rng(0)
    frame["text"] = phrases[rng.integers(0, len(phrases), len(frame))]
    return MarketData(market.opens, market.closes, documents=PointInTimeStore(frame))


def test_sentiment_signal_passes_the_truncation_test(market: MarketData) -> None:
    data = _with_text(market)
    report = truncation_test(SentimentSignal(KeywordFixtureModel()), data)
    assert report.passed, report
    assert report.mismatched_cells == 0


def test_sentiment_signal_with_cutoff_passes_the_truncation_test(market: MarketData) -> None:
    data = _with_text(market)
    cutoff = data.dates[150].date()
    signal = SentimentSignal(KeywordFixtureModel(training_cutoff=cutoff))
    report = truncation_test(signal, data)
    assert report.passed, report
    scores = signal.compute(data)
    assert scores.loc[: pd.Timestamp(cutoff)].isna().all().all()
    assert scores.loc[data.dates[160] :].notna().any().any()


# --- Model-cutoff check and the report card -------------------------------------------


def test_cutoff_check_is_none_without_a_model() -> None:
    assert model_cutoff_check(MomentumSignal(), dt.date(2024, 1, 2)) is None
    no_cutoff = SentimentSignal(KeywordFixtureModel(training_cutoff=None))
    assert model_cutoff_check(no_cutoff, dt.date(2024, 1, 2)) is None


@pytest.mark.parametrize(
    ("start", "passed"),
    [(dt.date(2024, 1, 3), True), (dt.date(2024, 1, 2), False), (dt.date(2023, 1, 1), False)],
)
def test_cutoff_check_passes_only_when_the_audit_starts_after(start: dt.date, passed: bool) -> None:
    signal = SentimentSignal(KeywordFixtureModel(training_cutoff=dt.date(2024, 1, 2)))
    check = model_cutoff_check(signal, start)
    assert check is not None
    assert check.passed is passed
    assert check.model_id == "test-fixture/keyword"
    assert check.cutoff_source == "test fixture"


def test_cutoff_summary_rejects_an_inconsistent_result() -> None:
    with pytest.raises(ValueError, match="passed must be true exactly"):
        ModelCutoffSummary(
            model_id="m",
            training_cutoff=dt.date(2024, 1, 2),
            cutoff_source=None,
            audit_start=dt.date(2024, 1, 1),
            passed=True,
        )


def test_audit_reports_the_cutoff_check_instead_of_the_caveat(market: MarketData) -> None:
    data = _with_text(market)
    cutoff = data.dates[0].date()  # the audit starts on the cutoff: overlap
    report = audit_signal(
        SentimentSignal(KeywordFixtureModel(training_cutoff=cutoff)), data, n_permutations=20
    )
    assert report.model_cutoff is not None
    assert not report.model_cutoff.passed
    assert MODEL_MEMORY_NOT_RUN not in report.checks_not_run
    assert report.verdict.value != "EDGE_SURVIVES"
    assert report.reasons[0].startswith("Audit period overlaps the model's training data")
    md = report.to_markdown()
    assert "## Model cutoff check" in md and "- Result: FAILED" in md
    assert AuditReport.model_validate_json(report.model_dump_json()) == report


def test_audit_without_a_model_keeps_the_caveat(market: MarketData) -> None:
    report = audit_signal(MomentumSignal(), market, n_permutations=20)
    assert report.model_cutoff is None
    assert MODEL_MEMORY_NOT_RUN in report.checks_not_run
    assert "Model cutoff check" not in report.to_markdown()


def test_committed_report_without_cutoff_still_validates() -> None:
    path = Path(__file__).resolve().parents[1] / "reports" / "momentum_us_sector_etfs.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "model_cutoff" not in raw
    report = AuditReport.model_validate(raw)
    assert report.model_cutoff is None


# --- FinBERT and Claude backends (no real model, no network) --------------------------


def test_finbert_scores_from_class_probabilities() -> None:
    pred = prediction_from_scores(
        [
            {"label": "positive", "score": 0.7},
            {"label": "negative", "score": 0.1},
            {"label": "neutral", "score": 0.2},
        ]
    )
    assert pred.label == "positive"
    assert pred.score == pytest.approx(0.6)
    with pytest.raises(ValueError, match="missing classes"):
        prediction_from_scores([{"label": "positive", "score": 1.0}])
    with pytest.raises(ValueError, match="unexpected FinBERT label"):
        prediction_from_scores([{"label": "bullish", "score": 1.0}])


def test_finbert_cutoff_is_declared_as_an_assumption() -> None:
    assert "Assumed upper bound" in CUTOFF_SOURCES[FINBERT_MODEL_ID]


def test_finbert_unavailable_without_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ModelUnavailable, match="uv sync --group sentiment"):
        FinBertModel()


def test_claude_unavailable_without_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(ModelUnavailable, match="anthropic not installed"):
        ClaudeModel()


def test_claude_model_cards() -> None:
    assert set(MODEL_CARDS) == {"claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"}
    haiku = MODEL_CARDS["claude-haiku-5-5"]
    assert (haiku.input_usd_per_mtok, haiku.output_usd_per_mtok) == (0.10, 0.50)
    assert haiku.training_cutoff == dt.date(2026, 6, 30)
    assert "fetched 2026-12-12" in haiku.source
    with pytest.raises(ValueError, match="no model card"):
        estimate_cost_usd(["x"], "claude-unknown")


def test_claude_cost_estimate_uses_chars_over_four() -> None:
    text = "x" * 8
    input_tokens = (len(SYSTEM_PROMPT) + 8) // 4 + 1
    expected = (input_tokens * 0.10 + MAX_TOKENS * 0.50) / 1e6
    assert estimate_cost_usd([text], "claude-haiku-5-5") == pytest.approx(expected)
    assert estimate_cost_usd([text, text], "claude-haiku-5-5") == pytest.approx(2 * expected)


def _response(
    stop_reason: str = "end_turn",
    parsed: SentimentOutput | None = None,
    category: str | None = None,
    text: str | None = None,
) -> SimpleNamespace:
    if text is None:
        text = parsed.model_dump_json() if parsed is not None else ""
    content = [SimpleNamespace(type="text", text=text)] if text else []
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=content,
        stop_details=SimpleNamespace(category=category) if category else None,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def test_claude_response_parsing() -> None:
    neg = result_from_response(_response(parsed=SentimentOutput(label="negative", confidence=0.8)))
    assert neg == Prediction("negative", -0.8)
    capped = result_from_response(_response(parsed=SentimentOutput(label="positive", confidence=3)))
    assert capped == Prediction("positive", 1.0)
    neutral = result_from_response(_response(parsed=SentimentOutput(label="neutral", confidence=1)))
    assert neutral == Prediction("neutral", 0.0)
    refused = result_from_response(_response("refusal", category="cyber"))
    assert refused == PredictionFailure("refused (category: cyber)")
    empty = result_from_response(_response("max_tokens"))
    assert isinstance(empty, PredictionFailure) and "max_tokens" in empty.reason
    cut = result_from_response(_response("max_tokens", text='{"label": "posi'))
    assert isinstance(cut, PredictionFailure) and "did not match the schema" in cut.reason


class _FakeAPIStatusError(Exception):
    status_code = 500


class _FakeAuthenticationError(_FakeAPIStatusError):
    status_code = 401


class _FakeRateLimitError(_FakeAPIStatusError):
    status_code = 429


class _FakeAPIConnectionError(Exception):
    pass


def _fake_anthropic() -> types.ModuleType:
    """TEST FIXTURE ONLY: stands in for the anthropic module's exception classes."""
    module = types.ModuleType("anthropic")
    module.APIStatusError = _FakeAPIStatusError  # type: ignore[attr-defined]
    module.AuthenticationError = _FakeAuthenticationError  # type: ignore[attr-defined]
    module.RateLimitError = _FakeRateLimitError  # type: ignore[attr-defined]
    module.APIConnectionError = _FakeAPIConnectionError  # type: ignore[attr-defined]
    return module


class FakeAnthropicClient:
    """TEST FIXTURE ONLY: replays queued responses or exceptions for messages.create."""

    def __init__(self, queue: list[Any]) -> None:
        self.queue = queue
        self.requests: list[dict[str, Any]] = []
        self.messages = self

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_claude_predict_tracks_usage_and_counts_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic())
    client = FakeAnthropicClient(
        [
            _response(parsed=SentimentOutput(label="positive", confidence=0.9)),
            _response("refusal", category="cyber"),
        ]
    )
    model = ClaudeModel("claude-haiku-5-5", client=client)
    results = model.predict(["good news", "other news"])
    assert results == [Prediction("positive", 0.9), PredictionFailure("refused (category: cyber)")]
    assert (model.input_tokens, model.output_tokens) == (200, 40)
    assert model.cost_usd == pytest.approx((200 * 0.10 + 40 * 0.50) / 1e6)
    request = client.requests[0]
    assert request["model"] == "claude-haiku-5-5"
    assert request["max_tokens"] == MAX_TOKENS
    assert request["output_config"]["effort"] == "low"
    schema = request["output_config"]["format"]["schema"]
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(SentimentOutput.model_fields)
    assert "output_format" not in request
    for banned in ("temperature", "top_p", "thinking"):
        assert banned not in request


def test_claude_auth_failure_on_first_call_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic())
    model = ClaudeModel(client=FakeAnthropicClient([_FakeAuthenticationError("bad key")]))
    with pytest.raises(ModelUnavailable, match="ant auth login"):
        model.predict(["x"])


def test_claude_missing_credentials_on_first_call_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The SDK reports "no credentials at all" as a TypeError when building the request.
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic())
    missing = TypeError("Could not resolve authentication method. Expected api_key ...")
    model = ClaudeModel(client=FakeAnthropicClient([missing]))
    with pytest.raises(ModelUnavailable, match="ant auth login"):
        model.predict(["x"])


def test_claude_unrelated_type_error_is_not_turned_into_a_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic())
    model = ClaudeModel(client=FakeAnthropicClient([TypeError("unexpected keyword 'foo'")]))
    with pytest.raises(TypeError, match="foo"):
        model.predict(["x"])


def test_claude_api_errors_are_recorded_and_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic())
    ok = _response(parsed=SentimentOutput(label="neutral", confidence=0.5))
    client = FakeAnthropicClient(
        [ok, _FakeRateLimitError("slow down"), _FakeAPIConnectionError("offline")]
    )
    model = ClaudeModel(client=client)
    model.predict(["a"])
    with pytest.raises(_FakeRateLimitError):
        model.predict(["b"])
    with pytest.raises(_FakeAPIConnectionError):
        model.predict(["c"])
    assert model.api_errors == {"rate_limit": 1, "connection": 1}


# --- Eval metrics ---------------------------------------------------------------------


def test_eval_metrics_match_a_hand_computed_confusion_matrix() -> None:
    gold = ["positive"] * 3 + ["negative"] * 2 + ["neutral"] * 4 + ["positive"]
    predicted = [
        "positive",
        "positive",
        "neutral",
        "negative",
        "positive",
        "neutral",
        "neutral",
        "negative",
        "neutral",
    ]
    results: list[PredictionResult] = [Prediction(p, 0.0) for p in predicted]  # type: ignore[arg-type]
    results.append(PredictionFailure("refused (category: None)"))
    result = evaluate(
        gold,  # type: ignore[arg-type]
        results,
        model_name="fixture",
        model_id="test-fixture/keyword",
        labelled_set="hand.csv",
        elapsed_seconds=2.0,
        cost_usd=0.05,
    )
    assert result.confusion["positive"] == {
        "positive": 2,
        "negative": 0,
        "neutral": 1,
        FAILED: 1,
    }
    assert result.confusion["negative"] == {"positive": 1, "negative": 1, "neutral": 0, FAILED: 0}
    assert result.confusion["neutral"] == {"positive": 0, "negative": 1, "neutral": 3, FAILED: 0}
    # positive: P = 2/3, R = 2/4, F1 = 4/7; negative: 1/2, 1/2, 1/2; neutral: 3/4, 3/4, 3/4.
    assert result.per_class["positive"].precision == pytest.approx(2 / 3)
    assert result.per_class["positive"].recall == pytest.approx(1 / 2)
    assert result.per_class["positive"].f1 == pytest.approx(4 / 7)
    assert result.per_class["negative"].f1 == pytest.approx(1 / 2)
    assert result.per_class["neutral"].f1 == pytest.approx(3 / 4)
    assert result.macro_f1 == pytest.approx(17 / 28)
    assert result.accuracy == pytest.approx(0.6)
    assert result.n_failed == 1
    assert result.failure_reasons == {"refused (category: None)": 1}
    assert result.seconds_per_1k_docs == pytest.approx(200.0)
    assert result.cost_per_1k_docs_usd == pytest.approx(5.0)
    md = result.to_markdown()
    assert "| Macro-F1 | 0.6071 |" in md
    assert "| positive | 2 | 0 | 1 | 1 |" in md


def test_eval_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="2 labels but 1 results"):
        evaluate(
            ["positive", "negative"],
            [Prediction("positive", 1.0)],
            model_name="m",
            model_id="m",
            labelled_set="x",
            elapsed_seconds=1.0,
            cost_usd=0.0,
        )


# --- Labelled-set loading -------------------------------------------------------------


def test_load_labelled_csv_and_jsonl(tmp_path: Path) -> None:
    csv_path = tmp_path / "set.csv"
    csv_path.write_text('text,label\n"Profit rose, again",Positive\nFlat,neutral\n')
    assert load_labelled(csv_path) == [
        LabelledDoc("Profit rose, again", "positive"),
        LabelledDoc("Flat", "neutral"),
    ]
    jsonl_path = tmp_path / "set.jsonl"
    jsonl_path.write_text('{"text": "Loss widened", "label": "negative"}\n\n')
    assert load_labelled(jsonl_path) == [LabelledDoc("Loss widened", "negative")]


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("bad.csv", "text,label\nx,bullish\n", "not one of"),
        ("cols.csv", "sentence,label\nx,positive\n", "needs 'text' and 'label'"),
        ("empty.csv", "text,label\n", "no labelled documents"),
        ("set.txt", "x", "expected a .csv or .jsonl"),
    ],
)
def test_load_labelled_rejects_bad_files(
    tmp_path: Path, name: str, content: str, message: str
) -> None:
    path = tmp_path / name
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_labelled(path)


def test_sample_docs_is_seeded() -> None:
    docs = [LabelledDoc(f"t{i}", "neutral") for i in range(50)]
    a = sample_docs(docs, 10, np.random.default_rng(3))
    b = sample_docs(docs, 10, np.random.default_rng(3))
    assert a == b and len(a) == 10
    assert [d.text for d in a] == sorted((d.text for d in a), key=lambda t: int(t[1:]))
    assert sample_docs(docs, None, np.random.default_rng(0)) == docs
    assert sample_docs(docs, 500, np.random.default_rng(0)) == docs


# --- CLI ------------------------------------------------------------------------------


def _labelled_file(tmp_path: Path) -> Path:
    path = tmp_path / "labelled.csv"
    rows = [
        ("beats estimates", "positive"),
        ("misses estimates", "negative"),
        ("flat quarter", "neutral"),
        ("refuse me", "neutral"),
    ]
    path.write_text("text,label\n" + "".join(f"{t},{lab}\n" for t, lab in rows))
    return path


def test_cli_skips_a_missing_labelled_set(tmp_path: Path) -> None:
    missing = tmp_path / "nope.csv"
    result = runner.invoke(
        app, ["eval-sentiment", "--labelled", str(missing), "--model", "finbert"]
    )
    assert result.exit_code == 0, result.output
    assert f"SKIPPED: labelled set not found at {missing}; see README" in result.output.replace(
        "\n", ""
    )


def test_cli_skips_an_unavailable_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(_: str) -> SentimentModel:
        raise ModelUnavailable("transformers/torch not installed: uv sync --group sentiment")

    monkeypatch.setitem(cli.SENTIMENT_MODELS, "finbert", unavailable)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "eval-sentiment",
            "--labelled",
            str(_labelled_file(tmp_path)),
            "--model",
            "finbert",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "SKIPPED finbert: transformers/torch not installed" in result.output
    assert not out.exists()


def test_cli_paid_model_needs_yes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = KeywordFixtureModel(price_per_doc=0.001)
    monkeypatch.setitem(cli.SENTIMENT_MODELS, "claude", lambda _: model)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "eval-sentiment",
            "--labelled",
            str(_labelled_file(tmp_path)),
            "--model",
            "claude",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Estimated cost: $0.0040" in result.output
    assert "pass --yes" in result.output
    assert model.calls == []
    assert not out.exists()


def test_cli_rejects_an_unknown_claude_model(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "eval-sentiment",
            "--labelled",
            str(_labelled_file(tmp_path)),
            "--model",
            "claude",
            "--claude-model",
            "claude-nonexistent",
        ],
    )
    assert result.exit_code != 0


def test_cli_writes_the_eval_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = KeywordFixtureModel(price_per_doc=0.001)
    monkeypatch.setitem(cli.SENTIMENT_MODELS, "claude", lambda _: model)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "eval-sentiment",
            "--labelled",
            str(_labelled_file(tmp_path)),
            "--model",
            "claude",
            "--out",
            str(out),
            "--yes",
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(model.calls) == 1
    stem = out / "sentiment_eval_claude-haiku-5-5"
    saved = json.loads(stem.with_suffix(".json").read_text())
    assert saved["n_docs"] == 4
    assert saved["n_failed"] == 1
    assert saved["accuracy"] == pytest.approx(0.75)
    assert saved["cost_per_1k_docs_usd"] == pytest.approx(1.0)
    assert "Sentiment eval" in stem.with_suffix(".md").read_text()


def test_cli_limit_samples_with_the_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def run(seed: int) -> list[str]:
        model = KeywordFixtureModel()
        monkeypatch.setitem(cli.SENTIMENT_MODELS, "finbert", lambda _: model)
        result = runner.invoke(
            app,
            [
                "eval-sentiment",
                "--labelled",
                str(_labelled_file(tmp_path)),
                "--model",
                "finbert",
                "--limit",
                "2",
                "--seed",
                str(seed),
                "--out",
                str(tmp_path / "out"),
            ],
        )
        assert result.exit_code == 0, result.output
        return model.calls[0]

    first = run(5)
    assert len(first) == 2
    assert run(5) == first


def test_finbert_unavailable_when_weights_cannot_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def pipeline(*args: Any, **kwargs: Any) -> Any:
        raise OSError("We couldn't connect to 'https://huggingface.co'")

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.pipeline = pipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    with pytest.raises(ModelUnavailable, match=r"could not load .* weights"):
        FinBertModel()


def test_cli_reports_spend_when_a_paid_run_fails_partway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Failing(KeywordFixtureModel):
        api_errors: ClassVar[dict[str, int]] = {"status_529": 1}

        def predict(self, texts: Sequence[str]) -> list[PredictionResult]:
            self.calls.append(list(texts))
            self.cost_usd = 0.0123  # billed before the failure
            raise RuntimeError("overloaded")

    model = Failing(price_per_doc=0.001)
    monkeypatch.setitem(cli.SENTIMENT_MODELS, "claude", lambda _: model)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "eval-sentiment",
            "--labelled",
            str(_labelled_file(tmp_path)),
            "--model",
            "claude",
            "--out",
            str(out),
            "--yes",
        ],
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, RuntimeError)
    flat = result.output.replace("\n", " ")
    assert "Spend so far: $0.0123" in flat
    assert "status_529" in flat
    assert not out.exists()


# --- Financial PhraseBank adapter and the in-sample caveat ----------------------------


def test_parse_phrasebank_splits_on_the_last_at_sign() -> None:
    from signal_audit.data.adapters.phrasebank import parse_phrasebank

    raw = "Profit rose to EUR 5m @ year end .@positive\r\nSales fell .@negative\n\n".encode(
        "latin-1"
    )
    assert parse_phrasebank(raw) == [
        ("Profit rose to EUR 5m @ year end .", "positive"),
        ("Sales fell .", "negative"),
    ]
    assert parse_phrasebank("Café opens .@neutral".encode("latin-1")) == [
        ("Café opens .", "neutral")
    ]


@pytest.mark.parametrize("line", ["no label here", "Sales fell .@bearish", "@positive"])
def test_parse_phrasebank_rejects_malformed_lines(line: str) -> None:
    from signal_audit.data.adapters.phrasebank import parse_phrasebank

    with pytest.raises(ValueError, match="line 1"):
        parse_phrasebank(line.encode("latin-1"))


def test_read_subset_and_write_csv_round_trip(tmp_path: Path) -> None:
    import zipfile

    from signal_audit.data.adapters.phrasebank import SUBSET_DIR, read_subset, write_csv
    from signal_audit.sentiment.labelled import load_labelled

    archive = tmp_path / "pb.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(f"{SUBSET_DIR}/Sentences_AllAgree.txt", 'Up , "strongly" .@positive\n')
    rows = read_subset(archive, "all")
    out = tmp_path / "labelled" / "financial_phrasebank.csv"
    write_csv(rows, out)
    docs = load_labelled(out)
    assert [(d.text, d.label) for d in docs] == [('Up , "strongly" .', "positive")]
    with pytest.raises(ValueError, match="subset"):
        read_subset(archive, "90")


def _eval_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trained_on: tuple[str, ...], name: str
) -> tuple[Any, Path]:
    model = KeywordFixtureModel()
    model.trained_on = trained_on  # type: ignore[attr-defined]
    monkeypatch.setitem(cli.SENTIMENT_MODELS, "finbert", lambda _: model)
    labelled = _labelled_file(tmp_path)
    renamed = labelled.with_name(name)
    labelled.rename(renamed)
    out = tmp_path / "out"
    result = runner.invoke(
        app, ["eval-sentiment", "--labelled", str(renamed), "--model", "finbert", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    return result, out / "sentiment_eval_finbert.json"


def test_eval_flags_a_model_trained_on_the_labelled_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, saved = _eval_with(
        tmp_path, monkeypatch, ("financial_phrasebank",), "financial_phrasebank.csv"
    )
    caveats = json.loads(saved.read_text())["caveats"]
    assert len(caveats) == 1 and "in-sample" in caveats[0]
    assert "Caveat" in result.output
    assert "**Caveat:**" in saved.with_suffix(".md").read_text()


def test_eval_has_no_caveat_for_an_unseen_labelled_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, saved = _eval_with(tmp_path, monkeypatch, ("financial_phrasebank",), "other_set.csv")
    assert json.loads(saved.read_text())["caveats"] == []


def test_finbert_declares_phrasebank_as_training_data() -> None:
    assert "financial_phrasebank" in FinBertModel.trained_on


def test_score_cache_is_keyed_by_the_model_cache_tag(tmp_path: Path) -> None:
    from signal_audit.sentiment.cache import DiskCachedModel

    first = KeywordFixtureModel()
    first.cache_tag = "prompt-v1"  # type: ignore[attr-defined]
    DiskCachedModel(first, tmp_path).predict(["beats estimates"])
    second = KeywordFixtureModel()
    second.cache_tag = "prompt-v2"  # type: ignore[attr-defined]
    cached = DiskCachedModel(second, tmp_path)
    cached.predict(["beats estimates"])
    assert cached.hits == 0 and cached.misses == 1
    assert len(list(tmp_path.glob("*.jsonl"))) == 2


def test_claude_cache_tag_follows_the_prompt() -> None:
    from signal_audit.sentiment import claude

    assert len(claude.PROMPT_FINGERPRINT) == 12
    assert claude.ClaudeModel.cache_tag.fget is not None  # type: ignore[attr-defined]
