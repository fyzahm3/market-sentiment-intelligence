"""A disk cache of sentiment scores, so a rerun does not score the same text again.

Scores are keyed by the SHA-256 of the exact text, the model id and the
model's ``cache_tag`` (if it has one: a fingerprint of anything else that
changes its output, such as Claude's prompt and output schema), and kept in one
JSON-lines file per model and tag under a gitignored directory (the CLI uses
``data/cache/sentiment_scores/``). Only successful predictions are cached; a
failure is retried on the next run. This is only valid for deterministic
models, such as FinBERT in eval mode.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

from signal_audit.sentiment.base import Prediction, PredictionResult, SentimentModel


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_file(cache_dir: Path, model_id: str, tag: str = "") -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
    suffix = f"__{re.sub(r'[^A-Za-z0-9]+', '', tag)}" if tag else ""
    return cache_dir / f"{safe}{suffix}.jsonl"


class DiskCachedModel:
    """Wraps a model; texts already scored by the same model id are read from disk."""

    def __init__(self, model: SentimentModel, cache_dir: Path) -> None:
        self.inner = model
        self.path = cache_file(cache_dir, model.model_id, str(getattr(model, "cache_tag", "")))
        self.hits = 0
        self.misses = 0
        self._scores: dict[str, Prediction] = {}
        if self.path.exists():
            for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if row["model_id"] != model.model_id:
                        raise ValueError(f"model id {row['model_id']!r}")
                    self._scores[row["text_sha256"]] = Prediction(row["label"], row["score"])
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{self.path}:{number}: bad cache line ({exc})") from exc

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
        unseen = [t for t in texts if text_sha256(t) not in self._scores]
        return self.inner.estimate_cost_usd(unseen)

    def predict(self, texts: Sequence[str]) -> list[PredictionResult]:
        keys = [text_sha256(t) for t in texts]
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in self._scores and key not in missing:
                missing[key] = text
        self.hits += sum(1 for k in keys if k in self._scores)
        self.misses += len(missing)
        fresh: dict[str, PredictionResult] = {}
        if missing:
            results = self.inner.predict(list(missing.values()))
            if len(results) != len(missing):
                raise RuntimeError(
                    f"{self.inner.name} returned {len(results)} results for {len(missing)} texts"
                )
            fresh = dict(zip(missing, results, strict=True))
            lines = [
                json.dumps(
                    {
                        "model_id": self.model_id,
                        "text_sha256": key,
                        "label": result.label,
                        "score": result.score,
                    }
                )
                for key, result in fresh.items()
                if isinstance(result, Prediction)
            ]
            if lines:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write("\n".join(lines) + "\n")
            self._scores.update({k: r for k, r in fresh.items() if isinstance(r, Prediction)})
        return [fresh[k] if k in fresh else self._scores[k] for k in keys]
