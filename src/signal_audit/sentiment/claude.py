"""Claude as a sentiment classifier, through the official ``anthropic`` SDK.

The SDK comes from the optional ``sentiment`` dependency group and is imported
in the constructor. Credentials are resolved by the SDK itself
(``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile); this module never
reads or stores a key. Every call costs money, so callers should print
:meth:`ClaudeModel.estimate_cost_usd` and get confirmation before predicting.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from signal_audit.sentiment.base import (
    ModelUnavailable,
    Prediction,
    PredictionFailure,
    PredictionResult,
)

MODEL_CARD_SOURCE = (
    "https://platform.claude.com/docs/en/about-claude/models/overview, fetched 2026-12-12"
)


@dataclass(frozen=True)
class ModelCard:
    """Published price (USD per million tokens) and training data cutoff."""

    input_usd_per_mtok: float
    output_usd_per_mtok: float
    # The source states a month ("Jun 2026"); the last day of that month is
    # used, which is the conservative reading.
    training_cutoff: dt.date
    source: str = MODEL_CARD_SOURCE


MODEL_CARDS: dict[str, ModelCard] = {
    "claude-haiku-5-5": ModelCard(0.10, 0.50, dt.date(2026, 6, 30)),
    "claude-sonnet-5-5": ModelCard(2.00, 10.00, dt.date(2026, 6, 30)),
    "claude-opus-5-5": ModelCard(4.00, 20.00, dt.date(2026, 6, 30)),
}
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"
MAX_TOKENS = 256
# Rough token estimate used before any call: about four characters per token.
CHARS_PER_TOKEN = 4

SYSTEM_PROMPT = (
    "You classify the sentiment of one short financial text from the point of view of an "
    "investor in the company it mentions. Answer positive, negative or neutral, and give "
    "your confidence in that label between 0 and 1. Judge only the text; do not use any "
    "knowledge of later events."
)


class SentimentOutput(BaseModel):
    """The structured answer Claude must return."""

    label: Literal["positive", "negative", "neutral"]
    confidence: float


# Structured outputs need a closed schema (additionalProperties false, all required).
# Format and effort go in one ``output_config`` so there is nothing to merge.
OUTPUT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["positive", "negative", "neutral"]},
        "confidence": {"type": "number"},
    },
    "required": ["label", "confidence"],
    "additionalProperties": False,
}
# Typed loosely: the SDK accepts this dict at runtime, and its TypedDicts vary by version.
OUTPUT_CONFIG: Any = {
    "effort": "low",
    "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
}


def model_card(model_id: str) -> ModelCard:
    try:
        return MODEL_CARDS[model_id]
    except KeyError:
        raise ValueError(
            f"no model card for {model_id!r}; known: {', '.join(MODEL_CARDS)}"
        ) from None


def cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    card = model_card(model_id)
    return (input_tokens * card.input_usd_per_mtok + output_tokens * card.output_usd_per_mtok) / 1e6


def estimate_cost_usd(texts: Sequence[str], model_id: str) -> float:
    """Upper-end cost estimate made without calling the API.

    Input tokens are estimated as (system prompt + text) characters / 4 per
    document. Output tokens are taken at ``MAX_TOKENS`` per document, the most
    a call can produce. Token counts from the API would be more accurate but
    cost a network call per document.
    """
    system_chars = len(SYSTEM_PROMPT)
    input_tokens = sum((system_chars + len(text)) // CHARS_PER_TOKEN + 1 for text in texts)
    return cost_usd(model_id, input_tokens, MAX_TOKENS * len(texts))


def result_from_response(response: Any) -> PredictionResult:
    """Read one ``messages.create`` response. Refusals and unparseable output are failures."""
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details is not None else None
        return PredictionFailure(f"refused (category: {category})")
    text = "".join(block.text for block in response.content if block.type == "text")
    if not text.strip():
        return PredictionFailure(f"no output (stop_reason: {response.stop_reason})")
    try:
        parsed = SentimentOutput.model_validate_json(text)
    except ValidationError as exc:
        return PredictionFailure(
            f"output did not match the schema (stop_reason: {response.stop_reason}): "
            f"{exc.error_count()} error(s)"
        )
    confidence = min(1.0, max(0.0, float(parsed.confidence)))
    sign = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}[parsed.label]
    return Prediction(label=parsed.label, score=sign * confidence)


# Fingerprint of everything besides the model id that shapes Claude's output.
# A disk cache of scores is keyed by it, so changing the prompt or schema can
# never return scores made with the old ones.
PROMPT_FINGERPRINT = hashlib.sha256(
    json.dumps([SYSTEM_PROMPT, OUTPUT_CONFIG], sort_keys=True, default=str).encode()
).hexdigest()[:12]


class ClaudeModel:
    """Claude classifier with structured outputs, one request per document.

    ``client`` is for injecting a preconfigured ``anthropic.Anthropic``; by
    default one is built with no arguments so the SDK resolves credentials.
    """

    name = "claude"

    def __init__(self, model_id: str = DEFAULT_CLAUDE_MODEL, *, client: Any | None = None) -> None:
        self._card = model_card(model_id)
        try:
            import anthropic
        except ImportError as exc:
            raise ModelUnavailable("anthropic not installed: uv sync --group sentiment") from exc
        self._anthropic = anthropic
        if client is None:
            try:
                client = anthropic.Anthropic()
            except anthropic.AuthenticationError as exc:
                raise ModelUnavailable(_auth_reason(exc)) from exc
        self._client = client
        self._model_id = model_id
        self._calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.api_errors: dict[str, int] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def cache_tag(self) -> str:
        return PROMPT_FINGERPRINT

    @property
    def training_cutoff(self) -> dt.date | None:
        return self._card.training_cutoff

    @property
    def cutoff_source(self) -> str | None:
        return self._card.source

    @property
    def cost_usd(self) -> float:
        return cost_usd(self._model_id, self.input_tokens, self.output_tokens)

    def estimate_cost_usd(self, texts: Sequence[str]) -> float:
        return estimate_cost_usd(texts, self._model_id)

    def predict(self, texts: Sequence[str]) -> list[PredictionResult]:
        return [self._classify(text) for text in texts]

    def _record_error(self, kind: str) -> None:
        self.api_errors[kind] = self.api_errors.get(kind, 0) + 1

    def _classify(self, text: str) -> PredictionResult:
        anthropic = self._anthropic
        first_call = self._calls == 0
        self._calls += 1
        try:
            response = self._client.messages.create(
                model=self._model_id,
                max_tokens=MAX_TOKENS,
                output_config=OUTPUT_CONFIG,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": text}],
            )
        except anthropic.AuthenticationError as exc:
            self._record_error("authentication")
            if first_call:
                raise ModelUnavailable(_auth_reason(exc)) from exc
            raise
        except anthropic.RateLimitError:
            self._record_error("rate_limit")
            raise
        except anthropic.APIStatusError as exc:
            self._record_error(f"status_{exc.status_code}")
            raise
        except anthropic.APIConnectionError:
            self._record_error("connection")
            raise
        except TypeError as exc:
            # With no API key, auth token or `ant auth login` profile, the SDK
            # fails when it builds the request ("Could not resolve authentication
            # method"), before anything is sent.
            if first_call and "authentication" in str(exc).lower():
                self._record_error("authentication")
                raise ModelUnavailable(_auth_reason(exc)) from exc
            raise
        self.input_tokens += int(response.usage.input_tokens)
        self.output_tokens += int(response.usage.output_tokens)
        return result_from_response(response)


def _auth_reason(exc: Exception) -> str:
    return (
        f"Claude credentials missing or rejected ({exc}). Run `ant auth login` or set "
        "ANTHROPIC_API_KEY."
    )
