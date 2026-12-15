"""Arctic Shift adapter: pagination, limits, point in time. No network, synthetic data only."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from signal_audit.data.adapters.arctic_shift import (
    AGGREGATE_COLUMNS,
    ArcticShiftClient,
    aggregate_mentions,
    engagement_frame,
    fetch_aggregates,
    tag_posts,
)
from signal_audit.data.pit import PointInTimeStore

T0 = 1_704_205_800  # 2024-01-02 14:30 UTC, a Tuesday session morning


def post(i: int, created: int, text: str = "plain words", author: str = "u1") -> dict[str, Any]:
    return {
        "id": f"p{i}",
        "author": author,
        "created_utc": created,
        "retrieved_on": created + 3600,
        "subreddit": "stocks",
        "title": text,
        "selftext": "",
        "score": 1,
        "num_comments": 0,
    }


class Server:
    """Synthetic archive: after and before both exclusive (as checked live), limit, sort=asc."""

    def __init__(self, posts: list[dict[str, Any]]) -> None:
        self.posts = posts
        self.calls: list[dict[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        q = dict(request.url.params)
        self.calls.append(q)
        rows = sorted(
            (p for p in self.posts if int(q["after"]) < p["created_utc"] < int(q["before"])),
            key=lambda p: p["created_utc"],
        )
        return httpx.Response(200, json={"data": rows[: int(q["limit"])], "error": None})


class Clock:
    def __init__(self) -> None:
        self.now = 1_797_154_300.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def client(
    handler: Callable[[httpx.Request], httpx.Response],
    clock: Clock | None = None,
    **kwargs: Any,
) -> ArcticShiftClient:
    clock = clock or Clock()
    return ArcticShiftClient(
        transport=httpx.MockTransport(handler),
        clock=clock.time,
        sleeper=clock.sleep,
        **kwargs,
    )


def test_pagination_across_ties_and_dedupe() -> None:
    # 150 posts: 120 share one second (more than a page), the rest are spread out.
    posts = [post(i, T0 + i) for i in range(30)] + [post(100 + i, T0 + 30) for i in range(120)]
    server = Server(posts)
    api = client(server)
    got = api.fetch_window("posts", "stocks", T0, T0 + 1000)
    ids = [str(p["id"]) for p in got]
    assert len(ids) == len(set(ids))
    # The tied second holds 120 > 100 posts: the first 100 are returned, and the
    # overflow is reported rather than hidden.
    assert api.stats.tie_overflows == 1
    assert {f"p{i}" for i in range(30)} <= set(ids)


def test_ties_across_page_boundary_are_not_dropped() -> None:
    # 99 distinct seconds then 3 posts tied on the last second straddle the page end.
    posts = [post(i, T0 + i) for i in range(99)] + [post(500 + i, T0 + 99) for i in range(3)]
    api = client(Server(posts))
    got = api.fetch_window("posts", "stocks", T0, T0 + 1000)
    assert {str(p["id"]) for p in got} == {str(p["id"]) for p in posts}
    assert api.stats.tie_overflows == 0


def test_rate_limit_one_request_per_second() -> None:
    clock = Clock()
    posts = [post(i, T0 + i) for i in range(150)]
    api = client(Server(posts), clock)
    api.fetch_window("posts", "stocks", T0, T0 + 1000)
    assert api.stats.requests >= 2
    assert sum(clock.sleeps) >= api.stats.requests - 1


def test_min_interval_cannot_go_below_one_second() -> None:
    with pytest.raises(ValueError):
        ArcticShiftClient(min_interval=0.2)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"X-RateLimit-Reset": "7"}, 7.0),
        ({"X-RateLimit-Reset-At": "1797154302000"}, 2.0),  # epoch ms; clock is at 1797154300 s
    ],
)
def test_429_waits_per_header(headers: dict[str, str], expected: float) -> None:
    clock = Clock()
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(429, headers=headers, json={"data": None, "error": "slow"})
        return httpx.Response(200, json={"data": [], "error": None})

    api = client(handler, clock)
    assert api.get_rows("/api/posts/search", {"after": 1}) == []
    assert api.stats.rate_limited == 1
    assert expected in clock.sleeps


def test_timeout_narrows_window_and_retries() -> None:
    posts = [post(i, T0 + i * 100) for i in range(8)]
    inner = Server(posts)

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        if int(q["before"]) - int(q["after"]) > 400:
            return httpx.Response(422, json={"data": None, "error": "Timeout. Maybe slow down"})
        return inner(request)

    api = client(handler)
    got = api.fetch_window("posts", "stocks", T0, T0 + 800)
    assert len(got) == 8
    assert api.stats.timeouts_narrowed >= 1
    assert api.stats.failed_requests >= 1
    assert api.stats.failed_windows == []


def test_unfetchable_window_is_reported_not_swallowed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"data": None, "error": "Timeout."})

    api = client(handler)
    assert api.fetch_window("posts", "stocks", T0, T0 + 200) == []
    assert api.stats.failed_windows
    assert api.stats.failed_requests >= 1


def test_5xx_retried_with_backoff_then_raises() -> None:
    clock = Clock()
    api = client(lambda r: httpx.Response(503), clock, max_retries=2)
    from signal_audit.data.adapters.arctic_shift import ArcticShiftError

    with pytest.raises(ArcticShiftError):
        api.get_rows("/api/posts/search", {"after": 1})
    assert api.stats.requests == 3
    assert api.stats.failed_requests == 3


def test_budget_stops_and_is_reported() -> None:
    posts = [post(i, T0 + i) for i in range(500)]
    server = Server(posts)
    api = client(server, max_requests=2)
    got = api.fetch_window("posts", "stocks", T0, T0 + 1000)
    assert api.stats.requests == 2
    assert api.stats.budget_exhausted
    assert api.stats.failed_windows
    assert 0 < len(got) < 500


def test_bare_list_envelope_is_accepted() -> None:
    api = client(lambda r: httpx.Response(200, json=[post(1, T0)]))
    assert len(api.get_rows("/api/posts/search", {"after": 1})) == 1


def test_cache_is_idempotent(tmp_path: Path) -> None:
    posts = [post(i, T0 + i) for i in range(150)]
    first = client(Server(posts), cache_dir=tmp_path)
    a = first.fetch_window("posts", "stocks", T0, T0 + 1000)
    assert first.stats.requests >= 2

    def boom(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network used despite cache")

    second = client(boom, cache_dir=tmp_path)
    b = second.fetch_window("posts", "stocks", T0, T0 + 1000)
    assert second.stats.requests == 0
    assert second.stats.cache_hits >= 2
    assert {p["id"] for p in a} == {p["id"] for p in b}


# -- point in time ----------------------------------------------------------

UNIVERSE = ["AAPL", "TSLA", "SPY"]


def test_knowledge_time_is_creation_for_the_post() -> None:
    p = post(1, T0, "buying $AAPL today")
    frame = tag_posts([p], UNIVERSE)
    assert list(frame["ticker"]) == ["AAPL"]
    assert frame["knowledge_time"].iloc[0] == frame["event_time"].iloc[0]
    assert frame["event_time"].iloc[0] == pd.Timestamp(T0, unit="s", tz="UTC")
    assert "score" not in frame.columns and "num_comments" not in frame.columns


def test_score_not_visible_before_retrieved_on() -> None:
    p = post(1, T0, "$AAPL ripping")
    p["score"] = 5000
    store = PointInTimeStore(engagement_frame([p], UNIVERSE))
    created = pd.Timestamp(T0, unit="s", tz="UTC")
    retrieved = created + pd.Timedelta(seconds=3600)
    assert store.as_of(created).empty
    assert store.as_of(retrieved - pd.Timedelta(seconds=1)).empty
    visible = store.as_of(retrieved)
    assert visible["score_at_retrieval"].iloc[0] == 5000
    assert "score" not in visible.columns


def test_engagement_skips_posts_without_retrieved_on() -> None:
    p = post(1, T0, "$AAPL")
    del p["retrieved_on"]
    assert engagement_frame([p], UNIVERSE).empty


def test_session_mapping_uses_close() -> None:
    # 2024-01-02 20:59:59 UTC is 15:59:59 ET -> that day's decision; 21:00:01 -> next session.
    before = int(pd.Timestamp("2024-01-02 20:59:59", tz="UTC").timestamp())
    after = int(pd.Timestamp("2024-01-02 21:00:01", tz="UTC").timestamp())
    saturday = int(pd.Timestamp("2024-01-06 15:00", tz="UTC").timestamp())
    posts = [
        post(1, before, "$AAPL", "a"),
        post(2, after, "$AAPL", "b"),
        post(3, saturday, "$AAPL", "c"),
    ]
    agg = aggregate_mentions(tag_posts(posts, UNIVERSE))
    assert [d.date().isoformat() for d in agg["session"]] == [
        "2024-01-02",
        "2024-01-03",
        "2024-01-08",
    ]


def test_aggregate_counts_posts_and_unique_authors() -> None:
    posts = [
        post(1, T0, "$AAPL and $TSLA", "alice"),
        post(2, T0 + 5, "AAPL again", "alice"),
        post(3, T0 + 9, "$AAPL", "bob"),
        post(4, T0 + 9, "$AAPL", "[deleted]"),
    ]
    agg = aggregate_mentions(tag_posts(posts, UNIVERSE, salt="s")).set_index("ticker")
    assert agg.loc["AAPL", "n_posts"] == 4
    assert agg.loc["AAPL", "n_unique_authors"] == 2
    assert agg.loc["TSLA", "n_posts"] == 1


def test_aggregates_hold_no_text_author_or_id(tmp_path: Path) -> None:
    posts = [post(1, T0, "secret words $AAPL", "alice_the_user")]
    server = Server(posts)
    result = fetch_aggregates(
        ["stocks"],
        UNIVERSE,
        pd.Timestamp("2024-01-02", tz="UTC"),
        pd.Timestamp("2024-01-03", tz="UTC"),
        out_dir=tmp_path / "agg",
        cache_dir=tmp_path / "cache",
        client=client(server),
    )
    on_disk = pd.read_parquet(result.path)
    assert tuple(on_disk.columns) == AGGREGATE_COLUMNS
    assert result.posts == 1 and result.posts_with_ticker == 1 and result.sessions == 1
    raw = result.path.read_bytes()
    for needle in (b"alice_the_user", b"secret words", b"p1"):
        assert needle not in raw
    assert json.dumps(on_disk.astype(str).values.tolist()).count("alice") == 0


def test_comments_off_by_default_and_counted_when_on(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "comments" in request.url.path:
            rows = [{"id": "c1", "created_utc": T0, "subreddit": "stocks", "body": "$AAPL!"}]
            return httpx.Response(200, json={"data": rows, "error": None})
        return Server([post(1, T0, "$AAPL")])(request)

    args = (
        ["stocks"],
        UNIVERSE,
        pd.Timestamp("2024-01-02", tz="UTC"),
        pd.Timestamp("2024-01-03", tz="UTC"),
    )
    off = fetch_aggregates(
        *args, out_dir=tmp_path / "a", cache_dir=tmp_path / "c", client=client(handler)
    )
    assert "n_comments" not in off.aggregates.columns
    on = fetch_aggregates(
        *args,
        out_dir=tmp_path / "b",
        cache_dir=tmp_path / "c",
        client=client(handler),
        include_comments=True,
    )
    assert on.aggregates["n_comments"].iloc[0] == 1


def test_incomplete_fetch_writes_no_aggregate_file(tmp_path: Path) -> None:
    # A partial file would be merged as complete and read missing posts as zero.
    posts = [post(i, T0 + i, "$AAPL up") for i in range(500)]
    result = fetch_aggregates(
        ["stocks"],
        UNIVERSE,
        pd.Timestamp("2024-01-02", tz="UTC"),
        pd.Timestamp("2024-01-03", tz="UTC"),
        out_dir=tmp_path / "agg",
        cache_dir=tmp_path / "cache",
        client=client(Server(posts), max_requests=1),
    )
    assert result.stats.budget_exhausted
    assert result.path is None
    assert not list((tmp_path / "agg").glob("*.parquet")) if (tmp_path / "agg").exists() else True


def test_after_is_exclusive_so_a_mixed_full_page_advances_without_loss() -> None:
    # Live check 2026-12-15: after=X omits posts created at X. A full page that
    # spans two seconds must not skip the rest of its last second.
    posts = [post(i, T0 + 1) for i in range(95)] + [post(100 + i, T0 + 2) for i in range(50)]
    api = client(Server(posts))
    got = api.fetch_window("posts", "stocks", T0, T0 + 10)
    assert len({str(p["id"]) for p in got}) == 145
    assert api.stats.tie_overflows == 0


def test_full_page_in_one_second_skips_only_that_second() -> None:
    posts = [post(i, T0 + 1) for i in range(100)] + [post(500, T0 + 2)]
    api = client(Server(posts))
    got = api.fetch_window("posts", "stocks", T0, T0 + 10)
    assert api.stats.tie_overflows == 1
    assert "p500" in {str(p["id"]) for p in got}
