"""Historical Reddit posts from the Arctic Shift archive, as ticker-level aggregates.

Arctic Shift (https://github.com/ArthurHeitmann/arctic_shift) is a community
archive, not Reddit's official API. It states no licence, offers a removal
request form, and gives no uptime guarantee. This module is deliberately gentle:
at most one request per second, a request budget, and a gitignored raw cache so
a repeated run asks for nothing twice.

Point in time:

* ``event_time`` and ``knowledge_time`` of a post (and of the fact that it
  exists) are both ``created_utc``: posts are public when created.
* ``score`` and ``num_comments`` are NOT known at ``created_utc``. The archive
  returns them as of ``retrieved_on`` or later, so ``engagement_frame`` stamps
  them with ``knowledge_time = retrieved_on`` under the names
  ``score_at_retrieval`` / ``num_comments_at_retrieval``. Aggregates drop them.

Raw titles, bodies and author names are used in memory for ticker tagging and
author counting, and are cached only under gitignored ``data/cache``. The
aggregates written to ``data/aggregates/arctic_shift/`` hold no text, no ids and
no authors (authors are salted-hashed in memory and only counted).

A live request on 2026-12-13 returned ``{"data": [...]}`` with no ``error``
key. Time-range searches on busy subreddits often answer HTTP 422
``{"data": null, "error": "Timeout..."}``, which the client narrows and retries.
A bare list is also accepted.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from signal_audit.data.adapters.reddit import posts_to_frame
from signal_audit.data.pit import PointInTimeStore
from signal_audit.sessions import decision_session, session_closes_utc, sessions_between

BASE_URL = "https://arctic-shift.photon-reddit.com"
USER_AGENT = "signal-audit-lab/0.1 (research; non-commercial)"
POST_FIELDS = "id,author,created_utc,retrieved_on,subreddit,title,selftext,score,num_comments"
PAGE_LIMIT = 100
MIN_WINDOW_SECONDS = 60
AGGREGATE_COLUMNS = ("session", "ticker", "n_posts", "n_unique_authors")
_MAX_RATE_WAIT = 300.0
_DELETED_AUTHORS = {"", "[deleted]", "[removed]", "AutoModerator"}


class ArcticShiftError(RuntimeError):
    """The archive kept failing for one request after bounded retries."""


class QueryTimeout(ArcticShiftError):
    """The server timed out; the caller should narrow the time window."""


@dataclass
class FetchStats:
    requests: int = 0
    cache_hits: int = 0
    rate_limited: int = 0
    failed_requests: int = 0
    timeouts_narrowed: int = 0
    tie_overflows: int = 0
    failed_windows: list[tuple[str, int, int]] = field(default_factory=list)
    budget_exhausted: bool = False


def _num(response: httpx.Response, name: str) -> float | None:
    raw = response.headers.get(name)
    try:
        return None if raw is None else float(raw)
    except ValueError:
        return None


class ArcticShiftClient:
    """Rate-limited, cached client for ``/api/posts/search`` (and comments, opt-in)."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 60.0,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
        min_interval: float = 1.0,
        max_requests: int | None = None,
        max_retries: int = 4,
        backoff_seconds: float = 2.0,
    ) -> None:
        if min_interval < 1.0:
            raise ValueError("min_interval must be at least 1 second")
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={"User-Agent": USER_AGENT},
            transport=transport,
            timeout=timeout,
        )
        self._cache_dir = cache_dir
        self._clock = clock
        self._sleep = sleeper
        self._min_interval = min_interval
        self._max_requests = max_requests
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        self._last_start: float | None = None
        self.stats = FetchStats()

    def close(self) -> None:
        self._http.close()

    # -- low level ---------------------------------------------------------

    def _cache_path(self, endpoint: str, params: Mapping[str, Any]) -> Path | None:
        if self._cache_dir is None:
            return None
        key = json.dumps([endpoint, sorted(params.items())], sort_keys=True)
        return self._cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def _throttle(self) -> None:
        if self._last_start is not None:
            wait = self._last_start + self._min_interval - self._clock()
            if wait > 0:
                self._sleep(wait)
        self._last_start = self._clock()

    def _rate_wait(self, response: httpx.Response) -> float:
        seconds = _num(response, "X-RateLimit-Reset")
        if seconds is not None:
            return min(max(seconds, 0.0), _MAX_RATE_WAIT)
        at = _num(response, "X-RateLimit-Reset-At")
        if at is not None:
            at_s = at / 1000.0 if at > 1e11 else at
            return min(max(at_s - self._clock(), 0.0), _MAX_RATE_WAIT)
        return self._backoff

    def _budget_left(self) -> bool:
        return self._max_requests is None or self.stats.requests < self._max_requests

    def get_rows(self, endpoint: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        """One page of rows. Raises ``QueryTimeout``, ``ArcticShiftError``, ``BudgetExhausted``."""
        path = self._cache_path(endpoint, params)
        if path is not None and path.exists():
            self.stats.cache_hits += 1
            return list(json.loads(path.read_text()))

        attempt = 0
        while True:
            if not self._budget_left():
                self.stats.budget_exhausted = True
                raise BudgetExhausted(f"request budget of {self._max_requests} used up")
            self._throttle()
            self.stats.requests += 1
            try:
                response = self._http.get(endpoint, params=dict(params))
            except httpx.TimeoutException as exc:
                self.stats.failed_requests += 1
                raise QueryTimeout(f"{endpoint}: client timeout") from exc
            except httpx.TransportError as exc:
                self.stats.failed_requests += 1
                if attempt >= self._max_retries:
                    raise ArcticShiftError(f"{endpoint}: {exc!r}") from exc
                self._sleep(self._backoff * 2**attempt)
                attempt += 1
                continue

            if response.status_code == 429:
                self.stats.rate_limited += 1
                if attempt >= self._max_retries:
                    self.stats.failed_requests += 1
                    raise ArcticShiftError(f"{endpoint}: still rate limited after retries")
                self._sleep(self._rate_wait(response))
                attempt += 1
                continue
            if response.status_code >= 500:
                self.stats.failed_requests += 1
                if attempt >= self._max_retries:
                    raise ArcticShiftError(f"{endpoint}: HTTP {response.status_code}")
                self._sleep(self._backoff * 2**attempt)
                attempt += 1
                continue

            rows = self._parse(endpoint, response)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rows))
            return rows

    def _parse(self, endpoint: str, response: httpx.Response) -> list[dict[str, Any]]:
        try:
            body = response.json()
        except ValueError as exc:
            self.stats.failed_requests += 1
            raise ArcticShiftError(f"{endpoint}: HTTP {response.status_code}, not JSON") from exc
        error = body.get("error") if isinstance(body, dict) else None
        data = body.get("data") if isinstance(body, dict) else body
        if error or response.status_code >= 400 or not isinstance(data, list):
            self.stats.failed_requests += 1
            message = f"{endpoint}: HTTP {response.status_code}: {error}"
            if "timeout" in str(error).lower():
                raise QueryTimeout(message)
            raise ArcticShiftError(message)
        return [dict(row) for row in data]

    # -- pagination --------------------------------------------------------

    def fetch_window(
        self,
        kind: str,
        subreddit: str,
        start: int,
        end: int,
        *,
        fields: str = POST_FIELDS,
    ) -> list[dict[str, Any]]:
        """All rows of ``kind`` (``posts`` or ``comments``) created in [start, end), epoch seconds.

        The API's ``after`` is exclusive (checked live 2026-12-15: ``after=X``
        omits a post created at X), so a window [lo, hi) is requested with
        ``after=lo - 1``, and rows are also filtered to [lo, hi) here in case
        ``before`` is inclusive. Pages with ``sort=asc``; after a full page the
        next request starts one second before its newest row, so rows tied at
        that second are re-read, then dedupes by id. A full page that sits
        entirely in one second cannot be paged past: the rest of that second is
        skipped and counted in ``stats.tie_overflows``. A timed-out page splits
        the remaining window in half. A sub-minute window that still fails, or a
        spent budget, ends the fetch early and is recorded in ``stats`` (never
        silently dropped).
        """
        endpoint = f"/api/{kind}/search"
        seen: dict[str, dict[str, Any]] = {}
        pending = [(start, end)]
        while pending:
            lo, hi = pending.pop(0)
            after = lo - 1  # exclusive lower bound: rows with created_utc > after
            while after + 1 < hi:
                params = {
                    "subreddit": subreddit,
                    "after": after,
                    "before": hi,
                    "limit": PAGE_LIMIT,
                    "sort": "asc",
                    "fields": fields,
                }
                try:
                    rows = self.get_rows(endpoint, params)
                except BudgetExhausted:
                    self.stats.failed_windows.append((subreddit, after + 1, hi))
                    return list(seen.values())
                except ArcticShiftError as exc:
                    first = after + 1
                    if isinstance(exc, QueryTimeout) and hi - first > MIN_WINDOW_SECONDS:
                        mid = first + (hi - first) // 2
                        self.stats.timeouts_narrowed += 1
                        pending[:0] = [(first, mid), (mid, hi)]
                        break
                    self.stats.failed_windows.append((subreddit, first, hi))
                    break
                in_window = [r for r in rows if lo <= int(r["created_utc"]) < hi]
                fresh = [r for r in in_window if str(r["id"]) not in seen]
                for row in fresh:
                    seen[str(row["id"])] = row
                if len(rows) < PAGE_LIMIT:
                    break
                times = [int(r["created_utc"]) for r in rows]
                last, oldest = max(times), min(times)
                if not fresh or oldest == last:
                    # A full page in one second: step past that second and say so.
                    self.stats.tie_overflows += 1
                    after = last
                else:
                    after = last - 1  # oldest > after, so this always advances
        return list(seen.values())


class BudgetExhausted(ArcticShiftError):
    """``max_requests`` was reached; the fetch stops with what it has."""


# --------------------------------------------------------------------------
# Pure transforms (no I/O)
# --------------------------------------------------------------------------

_EPOCH = pd.Timestamp(0, tz="UTC")


def _author_hash(author: object, salt: str) -> str | None:
    name = str(author or "")
    if name in _DELETED_AUTHORS:
        return None
    return hashlib.sha256(f"{salt}:{name}".encode()).hexdigest()[:16]


def tag_posts(
    posts: Sequence[Mapping[str, Any]], universe: Iterable[str], salt: str = ""
) -> pd.DataFrame:
    """One row per (post, ticker): ticker, event_time, knowledge_time, post_id, author_hash.

    Reuses ``posts_to_frame`` with a fetch time of the epoch so that
    ``knowledge_time`` is ``created_utc``. Its score and comment columns are
    dropped: they are not known at creation (see ``engagement_frame``).
    """
    frame = posts_to_frame(posts, universe, _EPOCH).drop(columns=["score", "num_comments"])
    authors = {str(p["id"]): _author_hash(p.get("author"), salt) for p in posts}
    frame["author_hash"] = frame["post_id"].map(authors)
    return frame


def engagement_frame(posts: Sequence[Mapping[str, Any]], universe: Iterable[str]) -> pd.DataFrame:
    """Per (post, ticker) score and comment count, known only from ``retrieved_on``.

    ``knowledge_time`` is ``retrieved_on`` (never earlier than creation), so a
    ``PointInTimeStore`` queried before that moment does not expose the numbers.
    Posts without ``retrieved_on`` are left out rather than guessed.
    """
    retrieved = {
        str(p["id"]): pd.Timestamp(float(p["retrieved_on"]), unit="s", tz="UTC")
        for p in posts
        if p.get("retrieved_on") is not None
    }
    frame = posts_to_frame(posts, universe, _EPOCH)
    frame = frame[frame["post_id"].isin(retrieved)].copy()
    stamps = frame["post_id"].map(retrieved)
    frame["knowledge_time"] = pd.concat([stamps, frame["event_time"]], axis=1).max(axis=1)
    frame = frame.rename(
        columns={"score": "score_at_retrieval", "num_comments": "num_comments_at_retrieval"}
    )
    for column in ("event_time", "knowledge_time"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame.reset_index(drop=True)


def tag_comments(comments: Sequence[Mapping[str, Any]], universe: Iterable[str]) -> pd.DataFrame:
    """One row per (comment, ticker). Comment bodies are read for tagging, then dropped."""
    as_posts = [{**c, "title": c.get("body", ""), "selftext": ""} for c in comments]
    return posts_to_frame(as_posts, universe, _EPOCH)[["ticker", "knowledge_time", "post_id"]]


def _by_session(frame: pd.DataFrame) -> pd.DataFrame:
    sessions = [decision_session(t) for t in frame["knowledge_time"]]
    return frame.assign(session=pd.to_datetime(sessions))


def aggregate_mentions(
    tagged: pd.DataFrame, tagged_comments: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Per (decision session, ticker): posts and distinct authors. No text, ids or authors.

    With ``tagged_comments`` an ``n_comments`` column is added.
    """
    columns = list(AGGREGATE_COLUMNS) + (["n_comments"] if tagged_comments is not None else [])
    if tagged.empty:
        posts = pd.DataFrame(
            {
                "session": pd.Series(dtype="datetime64[ns]"),
                "ticker": pd.Series(dtype="object"),
                "n_posts": pd.Series(dtype="int64"),
                "n_unique_authors": pd.Series(dtype="int64"),
            }
        )
    else:
        grouped = _by_session(tagged).groupby(["session", "ticker"])
        posts = pd.DataFrame(
            {
                "n_posts": grouped["post_id"].nunique(),
                "n_unique_authors": grouped["author_hash"].nunique(),
            }
        ).reset_index()
    if tagged_comments is not None:
        if tagged_comments.empty:
            counts = pd.DataFrame(
                {
                    "session": pd.Series(dtype="datetime64[ns]"),
                    "ticker": pd.Series(dtype="object"),
                    "n_comments": pd.Series(dtype="int64"),
                }
            )
        else:
            counts = (
                _by_session(tagged_comments)
                .groupby(["session", "ticker"])["post_id"]
                .nunique()
                .rename("n_comments")
                .reset_index()
            )
        posts = posts.merge(counts, on=["session", "ticker"], how="outer")
        count_cols = ["n_posts", "n_unique_authors", "n_comments"]
        posts[count_cols] = posts[count_cols].fillna(0).astype("int64")
    return posts[columns].sort_values(["session", "ticker"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Reading aggregates back: coverage and merging (pure)
# --------------------------------------------------------------------------

_AGGREGATE_NAME = re.compile(r"^(\d{8})_(\d{8})_([a-z0-9_-]+)\.parquet$")


@dataclass(frozen=True)
class AggregateFile:
    """One aggregate parquet: its fetch range [start, end) UTC and subreddit set."""

    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    subreddits: str  # sorted, lower-case, '-'-joined, as in the file name
    frame: pd.DataFrame


def parse_aggregate_name(name: str) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    """(start, end, subreddit set) from a name written by ``fetch_aggregates``."""
    match = _AGGREGATE_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"not an aggregate file name: {name!r}")
    start = pd.Timestamp(match.group(1), tz="UTC")
    end = pd.Timestamp(match.group(2), tz="UTC")
    if end <= start:
        raise ValueError(f"{name}: end is not after start")
    return start, end, match.group(3)


def covered_sessions(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Sessions whose whole decision window lies inside a fetch of [start, end).

    A post counts toward session S when it was created after the previous
    session's close and at or before S's close. S is covered only if that whole
    window was fetched: ``start <= previous close`` and ``S's close < end``.
    The sessions at the edges of a fetch are partial and are left out, so
    their counts are never mistaken for complete ones.
    """
    candidates = sessions_between(
        (start - pd.Timedelta(days=10)).date(), (end + pd.Timedelta(days=1)).date()
    )
    closes = session_closes_utc(candidates)
    previous = closes[:-1]
    current = closes[1:]
    keep = np.asarray((previous >= start) & (current < end), dtype=bool)
    return candidates[1:][keep]


@dataclass(frozen=True)
class MergedAggregates:
    """Complete per-session counts for one subreddit set.

    ``frame`` has a row for every covered session and ticker (zeros where no
    post mentioned it). ``sessions`` lists the covered sessions.
    """

    subreddits: str
    frame: pd.DataFrame
    sessions: pd.DatetimeIndex
    files: list[str]


def merge_aggregates(
    files: Sequence[AggregateFile], tickers: Sequence[str], subreddits: str | None = None
) -> MergedAggregates:
    """Combine aggregate files for one subreddit set into complete daily counts.

    Each file contributes only its covered sessions (``covered_sessions``),
    expanded to every ticker with zero counts where nothing was posted. Files
    whose ranges overlap must agree on every shared (session, ticker); if they
    do not, this raises ``ValueError`` naming both files rather than picking one.
    Counts for different subreddit sets cannot be combined (distinct authors
    would be double-counted), so with more than one set ``subreddits`` must
    name the one to use.
    """
    sets = sorted({f.subreddits for f in files})
    if not sets:
        raise ValueError("no aggregate files")
    if subreddits is None:
        if len(sets) > 1:
            raise ValueError(f"aggregates for several subreddit sets {sets}; choose one")
        chosen = sets[0]
    else:
        chosen = "-".join(sorted(s.strip().lower() for s in subreddits.split(",") if s.strip()))
        if chosen not in sets:
            raise ValueError(f"no aggregates for subreddit set {chosen!r}; found {sets}")
    wanted = [t.upper() for t in tickers]
    parts: list[pd.DataFrame] = []
    used: list[str] = []
    for f in sorted((f for f in files if f.subreddits == chosen), key=lambda f: f.name):
        sessions = covered_sessions(f.start, f.end)
        if len(sessions) == 0:
            continue
        missing = [c for c in AGGREGATE_COLUMNS if c not in f.frame.columns]
        if missing:
            raise ValueError(f"{f.name}: missing columns {missing}")
        rows = f.frame.assign(session=pd.to_datetime(f.frame["session"]).dt.as_unit("ns"))
        grid = pd.MultiIndex.from_product(
            [sessions.as_unit("ns"), wanted], names=["session", "ticker"]
        )
        counts = (
            rows.set_index(["session", "ticker"])[["n_posts", "n_unique_authors"]]
            .reindex(grid)
            .fillna(0)
            .astype("int64")
            .reset_index()
        )
        parts.append(counts.assign(file=f.name))
        used.append(f.name)
    if not parts:
        empty = pd.DataFrame(
            {
                "session": pd.Series(dtype="datetime64[ns]"),
                "ticker": pd.Series(dtype="object"),
                "n_posts": pd.Series(dtype="int64"),
                "n_unique_authors": pd.Series(dtype="int64"),
            }
        )
        return MergedAggregates(chosen, empty, pd.DatetimeIndex([]), used)
    combined = pd.concat(parts, ignore_index=True)
    distinct = combined.drop_duplicates(["session", "ticker", "n_posts", "n_unique_authors"])
    clash = distinct[distinct.duplicated(["session", "ticker"], keep=False)]
    if not clash.empty:
        first = clash.sort_values(["session", "ticker", "file"]).iloc[0]
        names = sorted(
            clash[(clash["session"] == first["session"]) & (clash["ticker"] == first["ticker"])][
                "file"
            ]
        )
        raise ValueError(
            f"conflicting counts for {first['session']:%Y-%m-%d} {first['ticker']} "
            f"in r/{chosen}: {', '.join(names)} ({len(clash)} conflicting rows in all)"
        )
    frame = distinct.drop(columns="file").sort_values(["session", "ticker"]).reset_index(drop=True)
    return MergedAggregates(
        chosen, frame, pd.DatetimeIndex(sorted(frame["session"].unique())), used
    )


def attention_store(merged: MergedAggregates) -> PointInTimeStore:
    """Merged counts as point-in-time records, known at each session's close."""
    sessions = pd.DatetimeIndex(merged.frame["session"])
    known = session_closes_utc(sessions) if len(sessions) else pd.DatetimeIndex([], tz="UTC")
    return PointInTimeStore(
        merged.frame.assign(
            event_time=pd.DatetimeIndex(known).as_unit("ns"),
            knowledge_time=pd.DatetimeIndex(known).as_unit("ns"),
        )
    )


# --------------------------------------------------------------------------
# Orchestration (I/O)
# --------------------------------------------------------------------------


def read_aggregate_files(directory: Path) -> list[AggregateFile]:
    """Every aggregate parquet in ``directory`` written by ``fetch_aggregates``.

    Files whose names do not follow that pattern raise ``ValueError``.
    """
    if not directory.is_dir():
        return []
    files = []
    for path in sorted(directory.glob("*.parquet")):
        start, end, subreddits = parse_aggregate_name(path.name)
        files.append(AggregateFile(path.name, start, end, subreddits, pd.read_parquet(path)))
    return files


@dataclass(frozen=True)
class FetchResult:
    stats: FetchStats
    posts: int
    posts_with_ticker: int
    sessions: int
    aggregates: pd.DataFrame
    # None when the fetch was incomplete: no aggregate file is written then,
    # because merge_aggregates would read the missing posts as zero mentions.
    path: Path | None


def fetch_aggregates(
    subreddits: Sequence[str],
    universe: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    out_dir: Path,
    cache_dir: Path,
    client: ArcticShiftClient | None = None,
    include_comments: bool = False,
    max_requests: int | None = None,
) -> FetchResult:
    """Fetch posts in [start, end) UTC, tag tickers, write the aggregate parquet."""
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware")
    owns = client is None
    api = client or ArcticShiftClient(cache_dir=cache_dir, max_requests=max_requests)
    salt = secrets.token_hex(16)
    try:
        posts: list[dict[str, Any]] = []
        comments: list[dict[str, Any]] = []
        for subreddit in subreddits:
            posts.extend(
                api.fetch_window("posts", subreddit, int(start.timestamp()), int(end.timestamp()))
            )
            if include_comments:
                comments.extend(
                    api.fetch_window(
                        "comments",
                        subreddit,
                        int(start.timestamp()),
                        int(end.timestamp()),
                        fields="id,created_utc,subreddit,body",
                    )
                )
    finally:
        if owns:
            api.close()
    unique = list({str(p["id"]): p for p in posts}.values())
    tagged = tag_posts(unique, universe, salt)
    tagged_comments = (
        tag_comments(list({str(c["id"]): c for c in comments}.values()), universe)
        if include_comments
        else None
    )
    aggregates = aggregate_mentions(tagged, tagged_comments)
    name = f"{start:%Y%m%d}_{end:%Y%m%d}_{'-'.join(sorted(s.lower() for s in subreddits))}.parquet"
    path: Path | None = out_dir / name
    if api.stats.failed_windows or api.stats.budget_exhausted:
        path = None
    else:
        assert path is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        aggregates.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    return FetchResult(
        stats=api.stats,
        posts=len(unique),
        posts_with_ticker=int(tagged["post_id"].nunique()) if not tagged.empty else 0,
        sessions=int(aggregates["session"].nunique()) if not aggregates.empty else 0,
        aggregates=aggregates,
        path=path,
    )
