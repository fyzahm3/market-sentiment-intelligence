"""The interface every sentiment model implements.

A sentiment model turns texts into a label and a score in [-1, 1]. Real
backends (FinBERT, Claude) import their heavy or paid dependencies lazily, in
their constructors, and raise :class:`ModelUnavailable` when a dependency or a
credential is missing. Callers must skip that model and say so; they must
never substitute another model under its name.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

Label = Literal["positive", "negative", "neutral"]
LABELS: tuple[Label, ...] = ("positive", "negative", "neutral")


class ModelUnavailable(Exception):
    """A model cannot run here: a dependency, weights or a credential is missing."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Prediction:
    """One document's sentiment.

    ``score`` is in [-1, 1]: P(positive) - P(negative) for models that return
    class probabilities, or the signed confidence for models that return a
    label and a confidence.
    """

    label: Label
    score: float

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"unknown label {self.label!r}")
        if not -1.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [-1, 1], got {self.score}")


@dataclass(frozen=True)
class PredictionFailure:
    """A document the model did not classify (refusal, unparseable output).

    Failures are returned in place of a prediction so they are counted and
    reported, never silently dropped.
    """

    reason: str


PredictionResult = Prediction | PredictionFailure


@runtime_checkable
class SentimentModel(Protocol):
    """A text classifier with a declared training cutoff and a known cost.

    ``training_cutoff`` is the last date whose text the model may have seen in
    training, or None when not declared. ``cutoff_source`` says where that date
    comes from. ``cost_usd`` is the cost of every call made so far, from real
    usage; ``estimate_cost_usd`` is an estimate made before any call.
    """

    @property
    def name(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    @property
    def training_cutoff(self) -> dt.date | None: ...

    @property
    def cutoff_source(self) -> str | None: ...

    @property
    def cost_usd(self) -> float: ...

    def estimate_cost_usd(self, texts: Sequence[str]) -> float: ...

    def predict(self, texts: Sequence[str]) -> list[PredictionResult]: ...
