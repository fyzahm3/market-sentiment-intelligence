"""Load a labelled sentiment set from disk.

The repository ships no labelled set. The intended one is Financial
PhraseBank (Malo et al. 2014, CC BY-NC-SA 3.0), which the user obtains and
converts to a CSV with ``text,label`` columns or a JSONL file with ``text``
and ``label`` keys. Labels must be ``positive``, ``negative`` or ``neutral``.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from signal_audit.sentiment.base import LABELS, Label


@dataclass(frozen=True)
class LabelledDoc:
    text: str
    label: Label


def _doc(text: object, label: object, where: str) -> LabelledDoc:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{where}: empty or missing text")
    clean = str(label).strip().lower()
    if clean not in LABELS:
        raise ValueError(f"{where}: label {label!r} is not one of {', '.join(LABELS)}")
    return LabelledDoc(text=text, label=clean)


def load_labelled(path: Path) -> list[LabelledDoc]:
    """Read ``.csv`` (header ``text,label``) or ``.jsonl``. Any bad row raises."""
    suffix = path.suffix.lower()
    docs: list[LabelledDoc] = []
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            if "text" not in fields or "label" not in fields:
                raise ValueError(f"{path}: CSV needs 'text' and 'label' columns, got {fields}")
            for i, row in enumerate(reader, start=2):
                docs.append(_doc(row["text"], row["label"], f"{path}:{i}"))
    elif suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for i, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"{path}:{i}: expected a JSON object")
                docs.append(_doc(record.get("text"), record.get("label"), f"{path}:{i}"))
    else:
        raise ValueError(f"{path}: expected a .csv or .jsonl file")
    if not docs:
        raise ValueError(f"{path}: no labelled documents")
    return docs


def sample_docs(
    docs: list[LabelledDoc], limit: int | None, rng: np.random.Generator
) -> list[LabelledDoc]:
    """At most ``limit`` documents drawn without replacement, in file order."""
    if limit is None or limit >= len(docs):
        return list(docs)
    if limit < 1:
        raise ValueError("limit must be at least 1")
    chosen = np.sort(rng.choice(len(docs), size=limit, replace=False))
    return [docs[int(i)] for i in chosen]
