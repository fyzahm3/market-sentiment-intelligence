"""Model-cutoff check (PRD A8): did the model behind a signal train on the audit period?

A model that saw text from the audit period in training can score that text
with knowledge of what happened next. The truncation test cannot see this, so
the report card checks the dates instead: the audit period must start after
the model's declared training cutoff.
"""

from __future__ import annotations

import datetime as dt

from signal_audit.audit.report import ModelCutoffSummary


def model_cutoff_check(signal: object, start: dt.date) -> ModelCutoffSummary | None:
    """The check for a signal backed by a model that declares a training cutoff.

    Returns None for signals without a ``model`` attribute, or whose model
    declares no ``training_cutoff``; for those the check cannot be run.
    """
    model = getattr(signal, "model", None)
    if model is None:
        return None
    cutoff = getattr(model, "training_cutoff", None)
    if cutoff is None:
        return None
    if not isinstance(cutoff, dt.date):
        raise TypeError(f"training_cutoff must be a date, got {cutoff!r}")
    return ModelCutoffSummary(
        model_id=str(model.model_id),
        training_cutoff=cutoff,
        cutoff_source=getattr(model, "cutoff_source", None),
        audit_start=start,
        passed=start > cutoff,
    )
