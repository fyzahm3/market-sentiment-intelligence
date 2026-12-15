from __future__ import annotations

import datetime as dt
from pathlib import Path

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from signal_audit.cli import app
from signal_audit.data.adapters.edgar import (
    EdgarClient,
    EdgarError,
    EdgarSchemaError,
    fetch_8k_filings,
    html_to_text,
    list_8k_filings,
    load_edgar_documents,
    pad_cik,
    parse_acceptance,
    session_for_knowledge_time,
)
from signal_audit.data.pit import PointInTimeStore

UA = "Test Suite tests@example.invalid"

TICKERS = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft"},
}


def block(rows: list[tuple[str, str, str, str, str, str]]) -> dict[str, list[str]]:
    """rows: (accession, filingDate, acceptance, form, items, document)"""
    return {
        "accessionNumber": [r[0] for r in rows],
        "filingDate": [r[1] for r in rows],
        "reportDate": [r[1] for r in rows],
        "acceptanceDateTime": [r[2] for r in rows],
        "form": [r[3] for r in rows],
        "items": [r[4] for r in rows],
        "primaryDocument": [r[5] for r in rows],
    }


RECENT = block(
    [
        (
            "0000320193-24-000010",
            "2024-03-05",
            "2024-03-05T21:30:12.000Z",
            "8-K",
            "2.02,9.01",
            "a.htm",
        ),
        ("0000320193-24-000011", "2024-03-06", "2024-03-06T14:00:00.000Z", "10-Q", "", "q.htm"),
        (
            "0000320193-24-000012",
            "2024-03-07",
            "2024-03-07T15:00:00.000Z",
            "8-K/A",
            "5.02",
            "b.htm",
        ),
        (
            "0000320193-23-000001",
            "2023-01-05",
            "2023-01-05T15:00:00.000Z",
            "8-K",
            "7.01",
            "old.htm",
        ),
    ]
)
OLD = block(
    [("0000320193-22-000005", "2022-06-01", "2022-06-01T13:00:00.000Z", "8-K", "1.01", "c.htm")]
)
OLDER = block(
    [("0000320193-19-000005", "2019-06-01", "2019-06-01T13:00:00.000Z", "8-K", "1.01", "d.htm")]
)


def submissions(recent: dict[str, list[str]]) -> dict[str, object]:
    return {
        "cik": "320193",
        "filings": {
            "recent": recent,
            "files": [
                {
                    "name": "CIK0000320193-submissions-001.json",
                    "filingFrom": "2021-01-01",
                    "filingTo": "2022-12-31",
                },
                {
                    "name": "CIK0000320193-submissions-002.json",
                    "filingFrom": "2018-01-01",
                    "filingTo": "2019-12-31",
                },
            ],
        },
    }


class Site:
    def __init__(self, recent: dict[str, list[str]] = RECENT) -> None:
        self.recent = recent
        self.requests: list[httpx.Request] = []
        self.fail_docs: set[str] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            return httpx.Response(200, json=TICKERS)
        if url.endswith("CIK0000320193.json"):
            return httpx.Response(200, json=submissions(self.recent))
        if url.endswith("submissions-001.json"):
            return httpx.Response(200, json=OLD)
        if url.endswith("submissions-002.json"):
            return httpx.Response(200, json=OLDER)
        if "/Archives/edgar/data/320193/" in url:
            if url.rsplit("/", 1)[1] in self.fail_docs:
                return httpx.Response(404)
            return httpx.Response(200, text="<html><body><p>Hello&nbsp;world</p></body></html>")
        return httpx.Response(404)

    def urls(self) -> list[str]:
        return [str(r.url) for r in self.requests]


def client(site: Site, **kwargs: object) -> EdgarClient:
    sleeps: list[float] = []
    kwargs.setdefault("sleeper", sleeps.append)
    kwargs.setdefault("clock", lambda: 0.0)
    return EdgarClient(UA, transport=httpx.MockTransport(site), **kwargs)  # type: ignore[arg-type]


def test_pad_cik() -> None:
    assert pad_cik(320193) == "0000320193"
    assert pad_cik("1") == "0000000001"
    with pytest.raises(ValueError):
        pad_cik("abc")


def test_user_agent_required_and_sent() -> None:
    with pytest.raises(ValueError):
        EdgarClient("   ")
    site = Site()
    c = client(site)
    c.get("https://www.sec.gov/files/company_tickers.json")
    sent = site.requests[0].headers
    assert sent["user-agent"] == UA
    assert sent["accept-encoding"] == "gzip, deflate"


def test_recent_and_paginated_files_respect_date_range() -> None:
    site = Site()
    c = client(site)
    cik = "0000320193"
    got = list_8k_filings(c, "AAPL", cik, dt.date(2024, 1, 1), dt.date(2024, 12, 31))
    assert {f.accession for f in got} == {"0000320193-24-000010", "0000320193-24-000012"}
    assert not any("submissions-00" in u for u in site.urls())  # no overlap: no extra fetch

    site.requests.clear()
    got = list_8k_filings(c, "AAPL", cik, dt.date(2022, 1, 1), dt.date(2024, 12, 31))
    urls = site.urls()
    assert any(u.endswith("submissions-001.json") for u in urls)
    assert not any(u.endswith("submissions-002.json") for u in urls)
    assert "0000320193-22-000005" in {f.accession for f in got}


def test_8k_filter_keeps_amendments_flagged() -> None:
    c = client(Site())
    got = {
        f.accession: f
        for f in list_8k_filings(
            c, "AAPL", "0000320193", dt.date(2024, 1, 1), dt.date(2024, 12, 31)
        )
    }
    assert got["0000320193-24-000010"].is_amendment is False
    assert got["0000320193-24-000010"].items == "2.02,9.01"
    assert got["0000320193-24-000012"].is_amendment is True
    assert "0000320193-24-000011" not in got  # 10-Q
    assert got["0000320193-24-000010"].url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019324000010/a.htm"
    )


def test_missing_key_raises_naming_it() -> None:
    broken = {k: v for k, v in RECENT.items() if k != "acceptanceDateTime"}
    c = client(Site(broken))
    with pytest.raises(EdgarSchemaError, match="acceptanceDateTime"):
        list_8k_filings(c, "AAPL", "0000320193", dt.date(2024, 1, 1), dt.date(2024, 12, 31))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Z and zone-less values are read as New York time (conservative).
        ("2024-01-05T16:30:12.000Z", "2024-01-05 21:30:12+00:00"),
        ("2024-01-05T16:30:12Z", "2024-01-05 21:30:12+00:00"),
        ("2024-01-05T16:30:12", "2024-01-05 21:30:12+00:00"),
        ("2024-07-05T16:30:12.000Z", "2024-07-05 20:30:12+00:00"),
        ("2024-01-05T11:30:12-05:00", "2024-01-05 16:30:12+00:00"),
        ("2024-01-05T11:30:12.000-0500", "2024-01-05 16:30:12+00:00"),
    ],
)
def test_parse_acceptance(raw: str, expected: str) -> None:
    assert str(parse_acceptance(raw)) == expected


@pytest.mark.parametrize(
    "raw", ["", "20240105163012", "2024-01-05", "yesterday", "2024-13-05T00:00:00Z"]
)
def test_parse_acceptance_fails_loudly(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_acceptance(raw)


def test_rate_limiter_spacing() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def sleeper(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    c = EdgarClient(
        UA, transport=httpx.MockTransport(Site()), clock=lambda: now[0], sleeper=sleeper
    )
    for _ in range(3):
        c.get("https://www.sec.gov/files/company_tickers.json")
    assert sleeps == pytest.approx([0.2, 0.2])
    with pytest.raises(ValueError):
        EdgarClient(UA, requests_per_second=10)


def test_retry_on_429_honours_retry_after() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "30"})
        return httpx.Response(200, json={})

    sleeps: list[float] = []
    c = EdgarClient(
        UA, transport=httpx.MockTransport(handler), clock=lambda: 0.0, sleeper=sleeps.append
    )
    c.get("https://data.sec.gov/x")
    assert calls["n"] == 2
    assert 30.0 in sleeps


def test_retries_are_bounded() -> None:
    c = EdgarClient(
        UA,
        transport=httpx.MockTransport(lambda r: httpx.Response(503)),
        clock=lambda: 0.0,
        sleeper=lambda s: None,
        max_retries=2,
    )
    with pytest.raises(EdgarError, match="503"):
        c.get("https://data.sec.gov/x")
    assert c.requests == 3


def test_fetch_is_idempotent_and_writes_point_in_time_index(tmp_path: Path) -> None:
    site = Site()
    first = fetch_8k_filings(
        client(site), ["AAPL", "ZZZZ"], dt.date(2024, 1, 1), dt.date(2024, 12, 31), tmp_path
    )
    assert (first.tickers, first.filings_found, first.fetched, first.cached, first.failed) == (
        2,
        2,
        2,
        0,
        0,
    )
    assert first.unmapped == ["ZZZZ"]

    docs_before = sum("/Archives/" in u for u in site.urls())
    second = fetch_8k_filings(
        client(site), ["AAPL"], dt.date(2024, 1, 1), dt.date(2024, 12, 31), tmp_path
    )
    assert (second.fetched, second.cached) == (0, 2)
    assert sum("/Archives/" in u for u in site.urls()) == docs_before

    store = PointInTimeStore.from_parquet(tmp_path / "edgar" / "index.parquet")
    frame = store.frame
    assert len(frame) == 2
    row = frame[frame["accession"] == "0000320193-24-000010"].iloc[0]
    # "21:30:12Z" is read as 21:30 New York time (EST), i.e. 02:30 UTC next day.
    assert row["knowledge_time"] == row["event_time"] == pd.Timestamp("2024-03-06T02:30:12Z")
    assert row["session"] == "2024-03-06"  # accepted after the close of 2024-03-05
    assert row["items"] == "2.02,9.01"
    assert row["n_chars"] == len("Hello world")
    assert len(store.as_of(pd.Timestamp("2024-03-05T22:00:00Z"))) == 0
    assert len(store.as_of(pd.Timestamp("2024-03-06T03:00:00Z"))) == 1


def test_failed_fetch_is_counted_not_swallowed(tmp_path: Path) -> None:
    site = Site()
    site.fail_docs = {"b.htm"}
    summary = fetch_8k_filings(
        client(site), ["AAPL"], dt.date(2024, 1, 1), dt.date(2024, 12, 31), tmp_path
    )
    assert (summary.fetched, summary.failed) == (1, 1)
    assert "0000320193-24-000012" in summary.failures[0]
    assert "FAILED" in summary.describe()


def test_max_filings(tmp_path: Path) -> None:
    summary = fetch_8k_filings(
        client(Site()),
        ["AAPL"],
        dt.date(2024, 1, 1),
        dt.date(2024, 12, 31),
        tmp_path,
        max_filings=1,
    )
    assert summary.fetched == 1


def test_html_to_text() -> None:
    html = (
        "<html><head><title>x</title><style>p{}</style></head><body>"
        "<script>var a=1;</script><p>Item&nbsp;2.02 &amp; more</p><div>Line   two</div>"
        "</body></html>"
    )
    assert html_to_text(html) == "Item 2.02 & more\n\nLine two"


@pytest.mark.parametrize(
    ("stamp", "expected"),
    [
        # Tue 2024-03-05, EST: 16:00 ET = 21:00Z. At the close counts for that day.
        ("2024-03-05T21:00:00Z", "2024-03-05"),
        ("2024-03-05T21:00:01Z", "2024-03-06"),
        ("2024-03-05T14:30:00Z", "2024-03-05"),
        # EDT: 16:00 ET = 20:00Z.
        ("2024-07-02T20:00:00Z", "2024-07-02"),
        ("2024-07-02T20:00:01Z", "2024-07-03"),
        # Early close Wed 2024-07-03 at 13:00 ET = 17:00Z.
        ("2024-07-03T17:00:00Z", "2024-07-03"),
        ("2024-07-03T17:00:01Z", "2024-07-05"),  # 07-04 is a holiday
        # Saturday and Sunday go to Monday.
        ("2024-03-02T15:00:00Z", "2024-03-04"),
        ("2024-03-03T15:00:00Z", "2024-03-04"),
        # Friday after close goes to Monday.
        ("2024-03-01T22:00:00Z", "2024-03-04"),
        # Holiday Monday 2024-01-15 (MLK) goes to Tuesday.
        ("2024-01-15T15:00:00Z", "2024-01-16"),
    ],
)
def test_session_for_knowledge_time(stamp: str, expected: str) -> None:
    assert session_for_knowledge_time(pd.Timestamp(stamp)).isoformat() == expected


def test_session_requires_tz_aware() -> None:
    with pytest.raises(ValueError):
        session_for_knowledge_time(pd.Timestamp("2024-03-05T12:00:00"))


def test_cli_skips_without_user_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    universe = tmp_path / "u.txt"
    universe.write_text("AAPL\n")
    for value in (None, "   "):
        if value is not None:
            monkeypatch.setenv("SEC_USER_AGENT", value)
        result = CliRunner().invoke(
            app,
            [
                "edgar-fetch",
                "--universe",
                str(universe),
                "--start",
                "2024-01-01",
                "--end",
                "2024-02-01",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "SKIPPED: set SEC_USER_AGENT" in result.output


def test_cli_fetch_with_user_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from signal_audit import cli as cli_module

    site = Site()
    monkeypatch.setenv("SEC_USER_AGENT", UA)
    monkeypatch.setenv("SIGAUDIT_DATA_DIR", str(tmp_path / "cache"))
    cli_module.get_settings.cache_clear()
    real = cli_module.EdgarClient
    monkeypatch.setattr(
        cli_module,
        "EdgarClient",
        lambda ua: real(
            ua, transport=httpx.MockTransport(site), clock=lambda: 0.0, sleeper=lambda s: None
        ),
    )
    universe = tmp_path / "u.txt"
    universe.write_text("AAPL\n")
    result = CliRunner().invoke(
        app,
        [
            "edgar-fetch",
            "--universe",
            str(universe),
            "--start",
            "2024-01-01",
            "--end",
            "2024-12-31",
        ],
    )
    cli_module.get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert "fetched: 2" in result.output
    assert (tmp_path / "cache" / "edgar" / "index.parquet").exists()
    assert site.requests[1].headers["user-agent"] == UA


def test_acceptance_never_earlier_than_reading_z_as_utc() -> None:
    # Whatever the true zone of EDGAR's "Z" values, the chosen reading must
    # not make a filing known earlier than the literal UTC reading would.
    for raw in ("2024-01-05T09:00:00.000Z", "2024-07-05T15:59:59.000Z", "2024-03-10T02:30:00Z"):
        literal = pd.Timestamp(raw.replace("Z", "+00:00"))
        assert parse_acceptance(raw) >= literal


def test_range_uses_acceptance_date_not_filing_date() -> None:
    # Accepted 18:00 ET on the last day: filingDate is the next business day,
    # but it belongs in the range. Accepted 18:00 ET the day before the start:
    # filingDate equals the start, but it does not belong.
    rows = [
        ("0000000001-24-000001", "2024-02-01", "2024-01-31T18:00:00.000Z", "8-K", "2.02", "a.htm"),
        ("0000000001-24-000002", "2024-01-02", "2023-12-29T18:00:00.000Z", "8-K", "8.01", "b.htm"),
    ]
    c = client(Site(block(rows)))
    found = list_8k_filings(c, "AAPL", "0000320193", dt.date(2024, 1, 1), dt.date(2024, 1, 31))
    assert [f.accession for f in found] == ["0000000001-24-000001"]


def test_load_edgar_documents_reads_text_and_checks_hashes(tmp_path: Path) -> None:
    assert load_edgar_documents(tmp_path, ["AAPL"]) is None
    fetch_8k_filings(client(Site()), ["AAPL"], dt.date(2024, 1, 1), dt.date(2024, 12, 31), tmp_path)
    loaded = load_edgar_documents(tmp_path, ["aapl", "MSFT"])
    assert loaded is not None
    frame = loaded.documents
    assert len(frame) == loaded.filings_in_index == 2
    assert set(frame["text"]) == {"Hello world"}
    assert set(frame["form"]) == {"8-K", "8-K/A"}
    assert str(frame["knowledge_time"].dt.tz) == "UTC"
    assert (frame["knowledge_time"] == frame["event_time"]).all()
    assert any("1 of them 8-K/A" in line for line in loaded.describe())
    assert load_edgar_documents(tmp_path, ["MSFT"]).documents.empty  # type: ignore[union-attr]

    texts = sorted((tmp_path / "edgar" / "filings").rglob("*.txt"))
    texts[0].unlink()
    partial = load_edgar_documents(tmp_path, ["AAPL"])
    assert partial is not None and len(partial.documents) == 1
    assert len(partial.missing_text) == 1
    texts[1].write_text("edited", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the SHA-256"):
        load_edgar_documents(tmp_path, ["AAPL"])
