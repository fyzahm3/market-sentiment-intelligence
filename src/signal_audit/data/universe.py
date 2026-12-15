"""Ticker universe files: one ticker per line, ``#`` comments, blank lines ignored.

A file may declare how its members were chosen in a header comment::

    # survivorship: point-in-time
    # survivorship: current-constituents

``point-in-time`` means each ticker was a member at the time it is used, so
names that were later delisted or dropped are included. ``current-constituents``
means the list is today's members, which leaves out the losers that dropped
out and biases a backtest upward. A file without the header is ``unknown``.
The declaration is taken on trust; nothing here verifies it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

_TICKER = re.compile(r"^[A-Z0-9.\-]+$")
_SURVIVORSHIP = re.compile(r"^#\s*survivorship\s*:\s*(\S+)\s*$", re.IGNORECASE)


class Survivorship(StrEnum):
    POINT_IN_TIME = "point-in-time"
    CURRENT_CONSTITUENTS = "current-constituents"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Universe:
    tickers: list[str]
    survivorship: Survivorship


def parse_universe(text: str) -> list[str]:
    """Parse universe file contents into upper-case tickers, de-duplicated in order."""
    tickers: list[str] = []
    seen: set[str] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        ticker = line.upper()
        if not _TICKER.fullmatch(ticker):
            raise ValueError(f"line {number}: invalid ticker {line!r}")
        if ticker not in seen:
            seen.add(ticker)
            tickers.append(ticker)
    if not tickers:
        raise ValueError("universe is empty")
    return tickers


def parse_survivorship(text: str) -> Survivorship:
    """The ``# survivorship:`` declaration, or ``UNKNOWN`` without one.

    Raises ``ValueError`` for an unrecognised value or two declarations that
    disagree.
    """
    found: set[Survivorship] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        match = _SURVIVORSHIP.fullmatch(raw.strip())
        if match is None:
            continue
        value = match.group(1).lower()
        try:
            found.add(Survivorship(value))
        except ValueError as exc:
            allowed = ", ".join(s.value for s in Survivorship if s is not Survivorship.UNKNOWN)
            raise ValueError(
                f"line {number}: unknown survivorship {value!r} (allowed: {allowed})"
            ) from exc
    if len(found) > 1:
        raise ValueError(f"conflicting survivorship declarations: {sorted(found)}")
    return found.pop() if found else Survivorship.UNKNOWN


def parse_universe_file(text: str) -> Universe:
    return Universe(tickers=parse_universe(text), survivorship=parse_survivorship(text))


def load_universe(path: Path) -> list[str]:
    """Read a universe file. Raises ``ValueError`` if it is empty or has an invalid ticker."""
    return load_universe_file(path).tickers


def load_universe_file(path: Path) -> Universe:
    """Read a universe file with its survivorship declaration."""
    try:
        return parse_universe_file(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
