"""Metrics for a sentiment model on a labelled set. Pure: no I/O, no timing.

A document the model failed on (refusal, unparseable output) is scored as a
fourth predicted class, ``failed``. It counts as wrong for accuracy and as a
missed document (false negative) for its true class, so failures lower recall
and never flatter the result.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel

from signal_audit.sentiment.base import (
    LABELS,
    Label,
    Prediction,
    PredictionFailure,
    PredictionResult,
)

FAILED = "failed"


class ClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class EvalResult(BaseModel):
    model_name: str
    model_id: str
    labelled_set: str
    n_docs: int
    n_failed: int
    failure_reasons: dict[str, int]
    accuracy: float
    macro_f1: float
    per_class: dict[str, ClassMetrics]
    # confusion[true_label][predicted], predicted includes "failed".
    confusion: dict[str, dict[str, int]]
    seconds_per_1k_docs: float
    cost_usd: float
    cost_per_1k_docs_usd: float
    seed: int | None = None
    limit: int | None = None
    # Reasons the scores may not mean what they seem, e.g. the model was trained
    # on this labelled set. Shown at the top of the report.
    caveats: list[str] = []

    def to_markdown(self) -> str:
        predicted = [*LABELS, FAILED]
        lines = [
            f"# Sentiment eval: `{self.model_name}` ({self.model_id})",
            "",
            f"Labelled set: {self.labelled_set}, {self.n_docs} documents"
            + (f" (seeded sample, seed {self.seed}, limit {self.limit})" if self.limit else "")
            + ".",
            "",
            *[f"> **Caveat:** {caveat}\n" for caveat in self.caveats],
            "| Metric | Value |",
            "|---|---:|",
            f"| Accuracy | {self.accuracy:.4f} |",
            f"| Macro-F1 | {self.macro_f1:.4f} |",
            f"| Failed documents | {self.n_failed} |",
            f"| Seconds per 1k documents | {self.seconds_per_1k_docs:.2f} |",
            f"| Cost (USD) | {self.cost_usd:.4f} |",
            f"| Cost per 1k documents (USD) | {self.cost_per_1k_docs_usd:.4f} |",
            "",
            "Failed documents count as wrong and as missed for their true class.",
            "",
            "## Per class",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label in LABELS:
            m = self.per_class[label]
            lines.append(
                f"| {label} | {m.precision:.4f} | {m.recall:.4f} | {m.f1:.4f} | {m.support} |"
            )
        lines += [
            "",
            "## Confusion matrix (rows: true, columns: predicted)",
            "",
            "| True \\ Predicted | " + " | ".join(predicted) + " |",
            "|---|" + "---:|" * len(predicted),
        ]
        for label in LABELS:
            row = self.confusion[label]
            lines.append(f"| {label} | " + " | ".join(str(row[p]) for p in predicted) + " |")
        if self.failure_reasons:
            lines += ["", "## Failures", ""]
            lines += [f"- {reason}: {n}" for reason, n in sorted(self.failure_reasons.items())]
        lines += ["", "_This evaluates a text classifier. It is not investment advice._", ""]
        return "\n".join(lines)


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def evaluate(
    gold: Sequence[Label],
    results: Sequence[PredictionResult],
    *,
    model_name: str,
    model_id: str,
    labelled_set: str,
    elapsed_seconds: float,
    cost_usd: float,
    seed: int | None = None,
    limit: int | None = None,
    caveats: Sequence[str] = (),
) -> EvalResult:
    """Score ``results`` against ``gold``.

    ``elapsed_seconds`` is the wall time the caller measured around
    ``predict``; ``cost_usd`` is what those calls cost, from real usage.
    """
    if len(gold) != len(results):
        raise ValueError(f"{len(gold)} labels but {len(results)} results")
    if not gold:
        raise ValueError("cannot evaluate on an empty labelled set")
    for label in gold:
        if label not in LABELS:
            raise ValueError(f"unknown gold label {label!r}")

    confusion: dict[str, dict[str, int]] = {t: dict.fromkeys([*LABELS, FAILED], 0) for t in LABELS}
    reasons: Counter[str] = Counter()
    for truth, result in zip(gold, results, strict=True):
        if isinstance(result, Prediction):
            confusion[truth][result.label] += 1
        elif isinstance(result, PredictionFailure):
            confusion[truth][FAILED] += 1
            reasons[result.reason] += 1
        else:
            raise TypeError(f"unexpected result {result!r}")

    per_class: dict[str, ClassMetrics] = {}
    for label in LABELS:
        tp = confusion[label][label]
        predicted = sum(confusion[t][label] for t in LABELS)
        support = sum(confusion[label].values())
        precision = _safe_div(tp, predicted)
        recall = _safe_div(tp, support)
        per_class[label] = ClassMetrics(
            precision=precision,
            recall=recall,
            f1=_safe_div(2 * precision * recall, precision + recall),
            support=support,
        )

    n = len(gold)
    correct = sum(confusion[label][label] for label in LABELS)
    return EvalResult(
        model_name=model_name,
        model_id=model_id,
        labelled_set=labelled_set,
        n_docs=n,
        n_failed=sum(reasons.values()),
        failure_reasons=dict(reasons),
        accuracy=correct / n,
        macro_f1=sum(m.f1 for m in per_class.values()) / len(LABELS),
        per_class=per_class,
        confusion=confusion,
        seconds_per_1k_docs=elapsed_seconds / n * 1000,
        cost_usd=cost_usd,
        cost_per_1k_docs_usd=cost_usd / n * 1000,
        seed=seed,
        limit=limit,
        caveats=list(caveats),
    )
