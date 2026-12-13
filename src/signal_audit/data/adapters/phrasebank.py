"""Financial PhraseBank (Malo et al. 2014, CC BY-NC-SA 3.0) as a labelled CSV.

The dataset is not committed (non-commercial licence). ``fetch_phrasebank``
downloads the original zip from the Hugging Face dataset repository
``takala/financial_phrasebank`` into a gitignored folder and writes one
agreement subset as ``text,label`` CSV for ``sigaudit eval-sentiment``.
"""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

from signal_audit.sentiment.base import LABELS

HF_REPO = "takala/financial_phrasebank"
HF_FILE = "data/FinancialPhraseBank-v1.0.zip"
# Share of annotators who agreed on each sentence's label.
SUBSETS = {
    "all": "Sentences_AllAgree.txt",
    "75": "Sentences_75Agree.txt",
    "66": "Sentences_66Agree.txt",
    "50": "Sentences_50Agree.txt",
}
SUBSET_DIR = "FinancialPhraseBank-v1.0"


def parse_phrasebank(raw: bytes) -> list[tuple[str, str]]:
    """Parse ``sentence@label`` lines (Latin-1). Any malformed line raises."""
    rows: list[tuple[str, str]] = []
    for number, line in enumerate(raw.decode("latin-1").splitlines(), start=1):
        if not line.strip():
            continue
        text, sep, label = line.rpartition("@")
        label = label.strip()
        if not sep or not text.strip() or label not in LABELS:
            raise ValueError(f"line {number}: expected 'sentence@label', got {line[:80]!r}")
        rows.append((text.strip(), label))
    if not rows:
        raise ValueError("no sentences found")
    return rows


def write_csv(rows: list[tuple[str, str]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label"])
        writer.writerows(rows)


def read_subset(zip_path: Path, subset: str) -> list[tuple[str, str]]:
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {', '.join(SUBSETS)}; got {subset!r}")
    with zipfile.ZipFile(zip_path) as archive:
        return parse_phrasebank(archive.read(f"{SUBSET_DIR}/{SUBSETS[subset]}"))


def download_zip(cache_dir: Path) -> Path:
    """Download the original zip with ``huggingface_hub`` (sentiment dependency group)."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub not installed: uv sync --all-extras --group sentiment"
        ) from exc
    return Path(
        hf_hub_download(
            repo_id=HF_REPO, filename=HF_FILE, repo_type="dataset", local_dir=str(cache_dir)
        )
    )
