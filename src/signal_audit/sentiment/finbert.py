"""FinBERT (``ProsusAI/finbert``) run locally through Hugging Face ``transformers``.

``transformers`` and ``torch`` come from the optional ``sentiment`` dependency
group and are imported in the constructor, never at import time. Constructing
the model loads the weights, which downloads them on first use.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

from signal_audit.sentiment.base import (
    LABELS,
    Label,
    ModelUnavailable,
    Prediction,
    PredictionResult,
)

FINBERT_MODEL_ID = "ProsusAI/finbert"

# ASSUMPTION TO VERIFY. FinBERT was fine-tuned on Financial PhraseBank (Malo
# et al., published 2014) on top of BERT, whose pretraining corpus predates
# its 2018 release; ProsusAI's further financial pretraining used TRC2
# (Reuters, 2008-2010). No exact cutoff is published. 2019-12-31 is a
# conservative upper bound, not a documented date.
FINBERT_TRAINING_CUTOFF = dt.date(2019, 12, 31)

CUTOFF_SOURCES: dict[str, str] = {
    FINBERT_MODEL_ID: (
        "Assumed upper bound, not a published date: fine-tuned on Financial PhraseBank "
        "(Malo et al. 2014) on top of BERT (pretraining data up to 2018). 2019-12-31 is a "
        "conservative bound to verify."
    ),
}


def prediction_from_scores(scores: Sequence[Mapping[str, Any]]) -> Prediction:
    """Turn one document's class probabilities into a prediction.

    ``scores`` is the pipeline output for one text with every class returned:
    ``[{"label": "positive", "score": p}, ...]``. The score is
    P(positive) - P(negative); the label is the most probable class.
    """
    probs: dict[str, float] = {}
    for item in scores:
        label = str(item["label"]).lower()
        if label not in LABELS:
            raise ValueError(f"unexpected FinBERT label {item['label']!r}")
        probs[label] = float(item["score"])
    missing = [label for label in LABELS if label not in probs]
    if missing:
        raise ValueError(f"FinBERT output is missing classes {missing}")
    best: Label = max(LABELS, key=lambda label: probs[label])
    score = min(1.0, max(-1.0, probs["positive"] - probs["negative"]))
    return Prediction(label=best, score=score)


class FinBertModel:
    """Local FinBERT classifier. Deterministic: eval mode, no sampling."""

    name = "finbert"
    # Labelled sets this model was fine-tuned on. Evaluating on one of them is
    # in-sample, and the eval report says so.
    trained_on: tuple[str, ...] = ("financial_phrasebank",)

    def __init__(self, model_id: str = FINBERT_MODEL_ID, batch_size: int = 32) -> None:
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise ModelUnavailable(
                "transformers/torch not installed: uv sync --group sentiment"
            ) from exc
        self._model_id = model_id
        self._batch_size = batch_size
        self._torch = torch
        try:
            # Any: transformers' stubs do not describe top_k=None batch output.
            self._pipe: Any = pipeline("text-classification", model=model_id, top_k=None, device=-1)
        except OSError as exc:
            # transformers and huggingface_hub report missing or undownloadable
            # weights (offline, hub down, rate limited) as OSError subclasses.
            raise ModelUnavailable(f"could not load {model_id} weights: {exc}") from exc
        network: Any = self._pipe.model
        network.eval()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def training_cutoff(self) -> dt.date | None:
        return FINBERT_TRAINING_CUTOFF if self._model_id == FINBERT_MODEL_ID else None

    @property
    def cutoff_source(self) -> str | None:
        return CUTOFF_SOURCES.get(self._model_id)

    @property
    def cost_usd(self) -> float:
        return 0.0  # runs locally

    def estimate_cost_usd(self, texts: Sequence[str]) -> float:
        return 0.0

    def predict(self, texts: Sequence[str]) -> list[PredictionResult]:
        if not texts:
            return []
        with self._torch.inference_mode():
            outputs = self._pipe(list(texts), batch_size=self._batch_size, truncation=True)
        if len(outputs) != len(texts):
            raise RuntimeError(f"FinBERT returned {len(outputs)} results for {len(texts)} texts")
        return [prediction_from_scores(scores) for scores in outputs]
