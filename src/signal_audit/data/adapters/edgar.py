"""SEC EDGAR 8-K filings (official, free, no API key).

8-Ks are company event disclosures, used here as a "news" text source.

Point in time: ``event_time`` and ``knowledge_time`` are both the filing's
``acceptanceDateTime``, the moment EDGAR accepted it and disseminated it
publicly. Filings accepted after 17:30 ET are still treated as known at that
timestamp. The backtest decides at the close of T and trades at the open of
T+1, so a filing accepted after the close of T can only inform the decision at
the close of T+1. ``session_for_knowledge_time`` maps a timestamp to the first
NYSE session whose close is at or after it, which is the first decision date on
which the filing may be used. Values suffixed ``Z`` or without a zone are read
as New York time (see ``parse_acceptance``): until confirmed live this is the
reading that can only delay a filing, never move it earlier. The requested
date range applies to the acceptance date in New York, not ``filingDate``.

Fair access (https://www.sec.gov/os/webmaster-faq#developers): at most 10
requests per second, and a declared User-Agent with a name and contact email.
This client limits itself to 5 requests per second across all SEC hosts, takes
the User-Agent only from the caller (the CLI reads ``SEC_USER_AGENT``; there is
no default), and fetches only the requested tickers' submissions and the 8-K
primary documents in range.

Status: exercised against a mocked transport only. The submissions field names
(``accessionNumber``, ``filingDate``, ``reportDate``, ``acceptanceDateTime``,
``form``, ``items``, ``primaryDocument``) come from the SEC's published schema,
not from a live response; a missing key raises ``EdgarSchemaError`` naming it.
Nothing fetched from EDGAR is committed: it lands under ``data/cache/edgar/``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from signal_audit.sessions import NEW_YORK, decision_session

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/"

MAX_REQUESTS_PER_SECOND = 5.0  # SEC allows 10; stay well under.

# Keys the parallel arrays in a submissions JSON must contain.
REQUIRED_FILING_KEYS = (
    "accessionNumber",
    "filingDate",
    "reportDate",
    "acceptanceDateTime",
    "form",
    "items",
    "primaryDocument",
)
FORMS = ("8-K", "8-K/A")

INDEX_COLUMNS = [
    "ticker",
    "cik",
    "accession",
    "form",
    "is_amendment",
    "items",
    "filing_date",
    "event_time",
    "knowledge_time",
    "session",
    "url",
    "text_sha256",
    "n_chars",
]


class EdgarError(RuntimeError):
    """An EDGAR request failed after the bounded retries."""


class EdgarSchemaError(ValueError):
    """An EDGAR response lacked a field this adapter relies on."""


# --- pure helpers -----------------------------------------------------------


def pad_cik(cik: int | str) -> str:
    """CIK zero-padded to 10 digits, as the submissions URL requires."""
    digits = str(cik).strip()
    if not digits.isdigit() or int(digits) <= 0:
        raise ValueError(f"invalid CIK: {cik!r}")
    return f"{int(digits):010d}"


# Days of slack around the requested range when selecting on filingDate.
FILING_DATE_PAD_DAYS = 7

_ACCEPTANCE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(\.\d+)?(Z|[+-]\d{2}:?\d{2})?$")


def parse_acceptance(value: str) -> pd.Timestamp:
    """Parse ``acceptanceDateTime`` into a tz-aware UTC timestamp.

    A value with a numeric offset is read as given. A value suffixed ``Z`` or
    with no zone is read as New York wall-clock time. That is deliberate: the
    zone of the submissions API's ``Z`` values has not been confirmed against a
    live response, EDGAR's own headers give acceptance times in Eastern time,
    and reading them as Eastern can only make a filing known later than (or at
    the same time as) reading them as UTC, never earlier, so it cannot create
    look-ahead. Anything else raises ``ValueError``.
    """
    match = _ACCEPTANCE.fullmatch(str(value).strip())
    if match is None:
        raise ValueError(f"unrecognised acceptanceDateTime: {value!r}")
    day, clock, fraction, zone = match.groups()
    text = f"{day}T{clock}{fraction or ''}"
    try:
        if zone is None or zone == "Z":
            stamp = pd.Timestamp(text).tz_localize(
                NEW_YORK, ambiguous=False, nonexistent="shift_forward"
            )
        else:
            stamp = pd.Timestamp(text + (zone if ":" in zone else f"{zone[:3]}:{zone[3:]}"))
    except ValueError as exc:
        raise ValueError(f"unrecognised acceptanceDateTime: {value!r}") from exc
    return stamp.tz_convert("UTC")


def session_for_knowledge_time(knowledge_time: pd.Timestamp) -> dt.date:
    """First NYSE session whose close is at or after ``knowledge_time``.

    Delegates to :func:`signal_audit.sessions.decision_session`, the one shared
    rule for every source.
    """
    return decision_session(knowledge_time)


class _TextExtractor(HTMLParser):
    _BLOCKS = frozenset(
        {"p", "div", "br", "tr", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6", "hr"}
    )
    _SKIP = frozenset({"script", "style", "head"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCKS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self._BLOCKS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        return "".join(self._parts)


def html_to_text(document: str) -> str:
    """Plain text from an HTML filing: tags and scripts dropped, whitespace tidied."""
    extractor = _TextExtractor()
    extractor.feed(document)
    extractor.close()
    lines = (
        re.sub(r"[ \t\r\f\v\xa0]+", " ", line).strip() for line in extractor.text().split("\n")
    )
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


# --- HTTP client ------------------------------------------------------------


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None  # an HTTP-date; fall back to the backoff schedule


class EdgarClient:
    """Rate-limited, retrying GET client for the SEC hosts.

    One limiter covers every host. HTTP 429, 5xx and transport errors are
    retried with exponential backoff (``Retry-After`` honoured when larger),
    then raised as ``EdgarError``. Other 4xx raise immediately.
    """

    def __init__(
        self,
        user_agent: str,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        requests_per_second: float = MAX_REQUESTS_PER_SECOND,
        max_retries: int = 4,
        backoff_seconds: float = 2.0,
    ) -> None:
        if not user_agent.strip():
            raise ValueError("a User-Agent with a name and contact email is required by the SEC")
        if not 0 < requests_per_second <= MAX_REQUESTS_PER_SECOND:
            raise ValueError(f"requests_per_second must be in (0, {MAX_REQUESTS_PER_SECOND}]")
        self._http = httpx.Client(
            headers={"User-Agent": user_agent.strip(), "Accept-Encoding": "gzip, deflate"},
            transport=transport,
            timeout=timeout,
            follow_redirects=True,
        )
        self._clock = clock
        self._sleep = sleeper
        self._interval = 1.0 / requests_per_second
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        self._next_allowed: float | None = None
        self.requests = 0

    def close(self) -> None:
        self._http.close()

    def _throttle(self) -> None:
        now = self._clock()
        if self._next_allowed is not None and now < self._next_allowed:
            self._sleep(self._next_allowed - now)
            now = self._next_allowed
        self._next_allowed = now + self._interval

    def get(self, url: str) -> httpx.Response:
        attempt = 0
        while True:
            self._throttle()
            self.requests += 1
            try:
                response = self._http.get(url)
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise EdgarError(f"{url}: transport error {exc!r}") from exc
                self._sleep(self._backoff * 2**attempt)
                attempt += 1
                continue
            if response.status_code == 429 or response.status_code >= 500:
                if attempt >= self._max_retries:
                    raise EdgarError(
                        f"{url}: still {response.status_code} after {self._max_retries} retries"
                    )
                wait = self._backoff * 2**attempt
                hinted = _retry_after(response)
                if hinted is not None:
                    wait = max(wait, hinted)
                self._sleep(wait)
                attempt += 1
                continue
            if response.status_code >= 400:
                raise EdgarError(f"{url}: HTTP {response.status_code}")
            return response

    def get_json(self, url: str) -> Any:
        try:
            return self.get(url).json()
        except ValueError as exc:
            raise EdgarError(f"{url}: response is not valid JSON") from exc


# --- EDGAR endpoints --------------------------------------------------------


def load_ticker_map(client: EdgarClient) -> dict[str, str]:
    """Ticker to 10-digit CIK. The SEC does not guarantee its accuracy or scope."""
    body = client.get_json(TICKERS_URL)
    mapping: dict[str, str] = {}
    entries = body.values() if isinstance(body, Mapping) else body
    for entry in entries:
        for key in ("cik_str", "ticker"):
            if not isinstance(entry, Mapping) or key not in entry:
                raise EdgarSchemaError(f"company_tickers.json entry is missing {key!r}")
        mapping.setdefault(str(entry["ticker"]).upper(), pad_cik(entry["cik_str"]))
    return mapping


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: str  # 10-digit
    accession: str
    form: str
    items: str
    filing_date: dt.date
    event_time: pd.Timestamp
    primary_document: str

    @property
    def is_amendment(self) -> bool:
        return self.form == "8-K/A"

    @property
    def url(self) -> str:
        folder = self.accession.replace("-", "")
        return f"{ARCHIVES_URL}{int(self.cik)}/{folder}/{self.primary_document}"


def _columns(block: Mapping[str, Any], where: str) -> list[dict[str, Any]]:
    """Turn the parallel arrays of a submissions block into one dict per filing."""
    missing = [key for key in REQUIRED_FILING_KEYS if key not in block]
    if missing:
        raise EdgarSchemaError(f"{where}: missing key(s) {missing}")
    lengths = {len(block[key]) for key in REQUIRED_FILING_KEYS}
    if len(lengths) > 1:
        raise EdgarSchemaError(f"{where}: arrays have unequal lengths {sorted(lengths)}")
    count = lengths.pop()
    return [{key: block[key][i] for key in REQUIRED_FILING_KEYS} for i in range(count)]


def _need(body: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in body:
        raise EdgarSchemaError(f"{where}: missing key {key!r}")
    return body[key]


def list_8k_filings(
    client: EdgarClient, ticker: str, cik: str, start: dt.date, end: dt.date
) -> list[Filing]:
    """8-K and 8-K/A filings for one company with ``start <= filingDate <= end``.

    Older filings live in extra JSON files listed under ``filings.files``; only
    those whose ``filingFrom``..``filingTo`` range overlaps the request are
    fetched.
    """
    # filingDate is the next business day for filings accepted after 17:30 ET,
    # so select on a padded filingDate window and then on the acceptance date.
    padded_start = start - dt.timedelta(days=FILING_DATE_PAD_DAYS)
    padded_end = end + dt.timedelta(days=FILING_DATE_PAD_DAYS)
    top = client.get_json(f"{SUBMISSIONS_URL}CIK{cik}.json")
    filings = _need(top, "filings", f"CIK{cik}")
    blocks = [(_need(filings, "recent", f"CIK{cik} filings"), f"CIK{cik} filings.recent")]
    for extra in _need(filings, "files", f"CIK{cik} filings"):
        name = _need(extra, "name", f"CIK{cik} filings.files entry")
        first = dt.date.fromisoformat(_need(extra, "filingFrom", f"{name}"))
        last = dt.date.fromisoformat(_need(extra, "filingTo", f"{name}"))
        if last >= padded_start and first <= padded_end:
            blocks.append((client.get_json(f"{SUBMISSIONS_URL}{name}"), name))

    found: dict[str, Filing] = {}
    for block, where in blocks:
        for row in _columns(block, where):
            if row["form"] not in FORMS:
                continue
            filed = dt.date.fromisoformat(row["filingDate"])
            if not padded_start <= filed <= padded_end:
                continue
            accepted = parse_acceptance(row["acceptanceDateTime"])
            if not start <= accepted.tz_convert(NEW_YORK).date() <= end:
                continue
            accession = str(row["accessionNumber"])
            found[accession] = Filing(
                ticker=ticker,
                cik=cik,
                accession=accession,
                form=str(row["form"]),
                items=str(row["items"]),
                filing_date=filed,
                event_time=accepted,
                primary_document=str(row["primaryDocument"]),
            )
    return sorted(found.values(), key=lambda f: (f.event_time, f.accession), reverse=True)


# --- collection -------------------------------------------------------------


@dataclass
class EdgarSummary:
    tickers: int = 0
    unmapped: list[str] = field(default_factory=list)
    filings_found: int = 0
    fetched: int = 0
    cached: int = 0
    failed: int = 0
    failures: list[str] = field(default_factory=list)

    def describe(self) -> str:
        lines = [
            f"tickers: {self.tickers}",
            f"filings found: {self.filings_found}",
            f"fetched: {self.fetched}",
            f"cached (skipped): {self.cached}",
            f"failed: {self.failed}",
            f"unmapped tickers: {len(self.unmapped)}"
            + (f" ({', '.join(self.unmapped)})" if self.unmapped else ""),
        ]
        lines += [f"  FAILED {message}" for message in self.failures]
        return "\n".join(lines)


def edgar_dir(data_dir: Path) -> Path:
    return data_dir / "edgar"


def index_path(data_dir: Path) -> Path:
    return edgar_dir(data_dir) / "index.parquet"


def _text_path(data_dir: Path, filing: Filing) -> Path:
    return edgar_dir(data_dir) / "filings" / filing.cik / f"{filing.accession}.txt"


def _to_text(response: httpx.Response, name: str) -> str:
    body = response.text
    return html_to_text(body) if name.lower().endswith((".htm", ".html")) else body.strip()


def _row(filing: Filing, text: str) -> dict[str, Any]:
    return {
        "ticker": filing.ticker,
        "cik": filing.cik,
        "accession": filing.accession,
        "form": filing.form,
        "is_amendment": filing.is_amendment,
        "items": filing.items,
        "filing_date": filing.filing_date.isoformat(),
        "event_time": filing.event_time,
        "knowledge_time": filing.event_time,
        "session": session_for_knowledge_time(filing.event_time).isoformat(),
        "url": filing.url,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "n_chars": len(text),
    }


def _write_index(data_dir: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    new = pd.DataFrame(list(rows), columns=INDEX_COLUMNS)
    path = index_path(data_dir)
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
    new = new.drop_duplicates(["ticker", "accession"], keep="last")
    for column in ("event_time", "knowledge_time"):
        new[column] = pd.to_datetime(new[column], utc=True)
    new = new.sort_values(["knowledge_time", "ticker", "accession"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(path, index=False)


def fetch_8k_filings(
    client: EdgarClient,
    tickers: Iterable[str],
    start: dt.date,
    end: dt.date,
    data_dir: Path,
    *,
    max_filings: int | None = None,
) -> EdgarSummary:
    """Collect 8-K filings for ``tickers`` into ``data_dir/edgar``.

    Filings whose text is already cached are not fetched again. A failed
    fetch is counted and listed in the summary, never skipped silently.
    """
    if end < start:
        raise ValueError("end must not be before start")
    wanted = [t.upper() for t in tickers]
    summary = EdgarSummary(tickers=len(wanted))
    ticker_map = load_ticker_map(client)
    rows: list[dict[str, Any]] = []
    budget = max_filings

    for ticker in wanted:
        cik = ticker_map.get(ticker)
        if cik is None:
            summary.unmapped.append(ticker)
            continue
        try:
            filings = list_8k_filings(client, ticker, cik, start, end)
        except (EdgarError, EdgarSchemaError, ValueError) as exc:
            summary.failed += 1
            summary.failures.append(f"{ticker}: submissions: {exc}")
            continue
        summary.filings_found += len(filings)
        for filing in filings:
            if budget is not None:
                if budget <= 0:
                    break
                budget -= 1
            path = _text_path(data_dir, filing)
            try:
                if path.exists():
                    text = path.read_text(encoding="utf-8")
                    summary.cached += 1
                else:
                    text = _to_text(client.get(filing.url), filing.primary_document)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text, encoding="utf-8")
                    summary.fetched += 1
                rows.append(_row(filing, text))
            except (EdgarError, ValueError, OSError) as exc:
                summary.failed += 1
                summary.failures.append(f"{ticker} {filing.accession}: {exc}")
    if rows:
        _write_index(data_dir, rows)
    return summary


# --- reading the cache back -------------------------------------------------


@dataclass(frozen=True)
class EdgarDocuments:
    """Cached 8-K filings for a universe, as point-in-time documents with text."""

    documents: pd.DataFrame  # ticker, event_time, knowledge_time, accession, form, items, text
    filings_in_index: int
    missing_text: list[str]

    def describe(self) -> list[str]:
        frame = self.documents
        amendments = int((frame["form"] == "8-K/A").sum()) if len(frame) else 0
        lines = [
            f"EDGAR 8-K filings for the universe in the cache index: {self.filings_in_index}",
            f"Filings with cached text: {len(frame)} ({amendments} of them 8-K/A amendments)",
            f"Filings without cached text (left out): {len(self.missing_text)}",
        ]
        if len(frame):
            first = frame["knowledge_time"].min()
            last = frame["knowledge_time"].max()
            lines.append(f"Filings accepted {first:%Y-%m-%d} to {last:%Y-%m-%d}")
        return lines


def load_edgar_documents(data_dir: Path, tickers: Iterable[str]) -> EdgarDocuments | None:
    """Filings for ``tickers`` from the cache written by ``fetch_8k_filings``.

    Returns None when there is no index yet. Each filing's text is read from
    the cache and checked against the SHA-256 recorded in the index; a mismatch
    raises ``ValueError`` (the cache was changed after it was written). Filings
    whose text file is missing are left out and listed in ``missing_text``.
    """
    path = index_path(data_dir)
    if not path.exists():
        return None
    index = pd.read_parquet(path)
    missing_columns = [c for c in INDEX_COLUMNS if c not in index.columns]
    if missing_columns:
        raise ValueError(f"{path}: missing columns {missing_columns}")
    wanted = {t.upper() for t in tickers}
    index = index[index["ticker"].isin(wanted)].reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for record in index.itertuples(index=False):
        text_file = edgar_dir(data_dir) / "filings" / str(record.cik) / f"{record.accession}.txt"
        if not text_file.exists():
            missing.append(f"{record.ticker} {record.accession}")
            continue
        text = text_file.read_text(encoding="utf-8")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != record.text_sha256:
            raise ValueError(f"{text_file}: text does not match the SHA-256 in {path}")
        rows.append(
            {
                "ticker": record.ticker,
                "event_time": record.event_time,
                "knowledge_time": record.knowledge_time,
                "accession": record.accession,
                "form": record.form,
                "items": record.items,
                "text": text,
            }
        )
    frame = pd.DataFrame(
        rows,
        columns=["ticker", "event_time", "knowledge_time", "accession", "form", "items", "text"],
    )
    for column in ("event_time", "knowledge_time"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return EdgarDocuments(documents=frame, filings_in_index=len(index), missing_text=missing)
