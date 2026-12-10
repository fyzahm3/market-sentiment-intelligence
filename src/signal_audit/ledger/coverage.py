"""Which NYSE sessions each (signal, universe) pair recorded, and which it missed.

Pure computation over ledger entries: no I/O. A session counts as missed when
it lies between the pair's first ``as_of`` and the latest completed session and
has no entry. Holidays and weekends are not sessions, so they never count.
Missed sessions are never back-filled; this only reports them.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass

from signal_audit.ledger.ledger import LedgerEntry
from signal_audit.sessions import last_completed_session, sessions_between


@dataclass(frozen=True)
class Coverage:
    signal: str
    universe: str | None
    first: dt.date
    last: dt.date
    sessions: int
    recorded: int
    missed: tuple[dt.date, ...]


def coverage(entries: Iterable[LedgerEntry], now: dt.datetime) -> list[Coverage]:
    """Coverage per (signal, universe), sorted by signal then universe."""
    latest = last_completed_session(now)
    recorded: dict[tuple[str, str | None], set[dt.date]] = {}
    for entry in entries:
        recorded.setdefault((entry.signal, entry.universe), set()).add(entry.as_of)

    result: list[Coverage] = []
    for (signal, universe), days in sorted(
        recorded.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")
    ):
        first = min(days)
        expected = [ts.date() for ts in sessions_between(first, max(latest, first))]
        have = days & set(expected)
        result.append(
            Coverage(
                signal=signal,
                universe=universe,
                first=first,
                last=expected[-1],
                sessions=len(expected),
                recorded=len(have),
                missed=tuple(d for d in expected if d not in days),
            )
        )
    return result
