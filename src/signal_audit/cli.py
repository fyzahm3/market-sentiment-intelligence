"""Command-line entry point: ``sigaudit``."""

from __future__ import annotations

import datetime as dt
import difflib
import math
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from signal_audit import __version__
from signal_audit.audit.power import (
    DEFAULT_PLANTED_ICS,
    DEFAULT_UNIVERSE_SIZES,
    REAL_AUDIT_SESSIONS,
    PowerConfig,
    run_power_study,
)
from signal_audit.audit.report import AuditReport, Verdict
from signal_audit.audit.runner import (
    audit_signal,
    leak_suite_line,
    run_leak_suite,
    summarize_leak_suite,
)
from signal_audit.config import get_settings
from signal_audit.data.adapters.arctic_shift import (
    attention_store,
    fetch_aggregates,
    merge_aggregates,
    read_aggregate_files,
)
from signal_audit.data.adapters.edgar import EdgarClient, fetch_8k_filings, load_edgar_documents
from signal_audit.data.adapters.phrasebank import download_zip, read_subset, write_csv
from signal_audit.data.adapters.prices import PriceCacheError, PriceSource, load_prices_cached
from signal_audit.data.collector import collect_from_settings
from signal_audit.data.market import MarketData
from signal_audit.data.pit import PointInTimeStore
from signal_audit.data.sanity import FAILING_KINDS, check_prices
from signal_audit.data.synthetic import FactorMarketParams, synthetic_market
from signal_audit.data.universe import Universe, load_universe, load_universe_file
from signal_audit.integrity import run_integrity
from signal_audit.ledger import Ledger, LedgerError, OutcomeLog, coverage
from signal_audit.ledger.ledger import prediction_deadline
from signal_audit.ledger.outcomes import (
    OUTCOME_COST_BPS,
    due_entries,
    holding_window,
    score_entries,
)
from signal_audit.sentiment.base import ModelUnavailable, SentimentModel
from signal_audit.sentiment.cache import DiskCachedModel
from signal_audit.sentiment.claude import DEFAULT_CLAUDE_MODEL, MODEL_CARDS, ClaudeModel
from signal_audit.sentiment.eval import evaluate
from signal_audit.sentiment.finbert import FinBertModel
from signal_audit.sentiment.labelled import load_labelled, sample_docs
from signal_audit.sessions import (
    NEW_YORK,
    is_session,
    last_completed_session,
    seconds_until_recordable,
)
from signal_audit.signals.attention import DEFAULT_WINDOW, RedditAttentionSignal
from signal_audit.signals.base import Signal, align_scores
from signal_audit.signals.examples import MentionSpikeSignal, MomentumSignal, RandomSignal
from signal_audit.signals.planted import PeekAheadSignal
from signal_audit.signals.sentiment import EdgarSentimentSignal
from signal_audit.site.build import build_site, load_reports
from signal_audit.site.readme import (
    DEFAULT_SITE_URL,
    ReadmeMarkerError,
    render_results_block,
    replace_results_block,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Test whether a trading signal has a real edge. Not investment advice.",
)
ledger_app = typer.Typer(no_args_is_help=True, help="Record, score and verify the forward ledger.")
app.add_typer(ledger_app, name="ledger")
site_app = typer.Typer(no_args_is_help=True, help="Build the public static site.")
app.add_typer(site_app, name="site")
collect_app = typer.Typer(no_args_is_help=True, help="Collect point-in-time social data.")
app.add_typer(collect_app, name="collect")

console = Console()

_VERDICT_STYLE = {
    Verdict.LEAK_DETECTED: "bold red",
    Verdict.EDGE_SURVIVES: "bold green",
    Verdict.NO_EDGE: "yellow",
    Verdict.INCONCLUSIVE: "cyan",
}


@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(__version__)


@app.command()
def demo(
    seed: Annotated[int, typer.Option(help="Seed for the synthetic market.")] = 7,
    permutations: Annotated[int, typer.Option(help="Shuffles for the permutation test.")] = 500,
    out: Annotated[
        Path | None, typer.Option(help="Directory to write full report cards to.")
    ] = None,
) -> None:
    """Audit four reference signals on synthetic data with a planted effect."""
    console.print(
        "[dim]Synthetic data with a known planted effect. "
        "These results say nothing about real markets.[/dim]\n"
    )
    data = synthetic_market(seed=seed)
    signals: list[Signal] = [
        MentionSpikeSignal(),
        MomentumSignal(),
        RandomSignal(),
        PeekAheadSignal(),
    ]
    reports = [audit_signal(s, data, n_permutations=permutations) for s in signals]

    table = Table(title="Audit results")
    for column in _SUMMARY_COLUMNS:
        table.add_column(column)
    for report in reports:
        table.add_row(*_summary_row(report))
    console.print(table)

    for report in reports:
        console.print(f"\n[bold]{report.signal}[/bold]")
        for reason in report.reasons:
            console.print(f"  {reason}")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for report in reports:
            (out / f"{report.signal}.md").write_text(report.to_markdown(), encoding="utf-8")
            (out / f"{report.signal}.json").write_text(
                report.model_dump_json(indent=2), encoding="utf-8"
            )
        console.print(f"\nReport cards written to {out}/")


_SUMMARY_COLUMNS = (
    "Signal",
    "Verdict",
    "Leak check",
    "Sharpe @10bps",
    "Sharpe @25bps",
    "Perm. p",
    "Deflated Sharpe",
)


def _summary_row(report: AuditReport) -> list[str]:
    style = _VERDICT_STYLE[report.verdict]
    perf = report.performance_by_cost_bps
    void = "" if report.leak.passed else " (void)"
    return [
        report.signal,
        f"[{style}]{report.verdict.value}[/{style}]",
        "passed" if report.leak.passed else "FAILED",
        f"{perf['10'].sharpe:.2f}{void}",
        f"{perf['25'].sharpe:.2f}{void}",
        "-" if report.permutation_p_value is None else f"{report.permutation_p_value:.4f}",
        "-" if report.deflated_sharpe is None else f"{report.deflated_sharpe:.3f}",
    ]


# Signals that need nothing but prices. Document-based signals need a document
# source that does not exist for real data yet (milestone M2).
PRICE_SIGNALS: dict[str, Callable[[], Signal]] = {
    "momentum": MomentumSignal,
    # Pre-registered in docs/replications/sector_momentum.md.
    "momentum_6m": lambda: MomentumSignal(lookback=126, name="momentum_6m"),
    "random": RandomSignal,
}

_MAX_ISSUES_SHOWN = 20


def _iso_date(value: str, option: str) -> str:
    try:
        return dt.date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise typer.BadParameter(f"expected YYYY-MM-DD, got {value!r}", param_hint=option) from exc


def _load_checked_prices(
    tickers: list[str], start: str, end: str, *, refresh: bool, action: str
) -> tuple[MarketData, PriceSource, list[str]]:
    """Load prices and run the sanity checks, exiting with code 1 on any failure."""
    cache_dir = get_settings().data_dir
    try:
        data, source = load_prices_cached(tickers, start, end, cache_dir, refresh=refresh)
    except (RuntimeError, ValueError) as exc:
        # PriceCacheError is a RuntimeError; download failures surface here too.
        kind = "Price cache error" if isinstance(exc, PriceCacheError) else "Price load failed"
        console.print(f"[bold red]{kind}:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"Prices: {source.describe()}")
    console.print(f"Cache: {source.cache_file}")
    sanity = check_prices(data)
    checks = sanity.to_lines()
    console.print("Data checks:")
    for line in checks:
        console.print(f"  {line}")
    if not sanity.passed:
        failing = [i for i in sanity.issues if i.kind in FAILING_KINDS]
        console.print(
            f"[bold red]Price sanity checks failed ({len(failing)} issue(s)); "
            f"not {action}.[/bold red]"
        )
        for issue in failing[:_MAX_ISSUES_SHOWN]:
            console.print(f"  {issue.kind} {issue.date:%Y-%m-%d} {issue.ticker}: {issue.detail}")
        if len(failing) > _MAX_ISSUES_SHOWN:
            console.print(f"  ... and {len(failing) - _MAX_ISSUES_SHOWN} more")
        raise typer.Exit(code=1)
    return data, source, checks


@app.command()
def audit(
    signal: Annotated[str, typer.Option(help=f"Signal to audit: {', '.join(PRICE_SIGNALS)}.")],
    universe: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False, help="Ticker file: one per line, # comments allowed."
        ),
    ],
    start: Annotated[str, typer.Option(help="First date, YYYY-MM-DD.")],
    end: Annotated[str, typer.Option(help="End date, YYYY-MM-DD (exclusive, as in yfinance).")],
    top_k: Annotated[int, typer.Option(min=1, help="Tickers held each day.")] = 3,
    permutations: Annotated[
        int, typer.Option(min=1, help="Shuffles for the permutation test.")
    ] = 500,
    seed: Annotated[int, typer.Option(help="Seed for the permutation test.")] = 0,
    n_trials: Annotated[
        int, typer.Option(min=1, help="Variants of this signal tried, for the deflated Sharpe.")
    ] = 1,
    out: Annotated[Path | None, typer.Option(help="Directory to write the report card to.")] = None,
    refresh: Annotated[
        bool, typer.Option(help="Download prices again instead of using the cache.")
    ] = False,
) -> None:
    """Audit a price-only signal on real daily prices for a ticker universe."""
    if signal not in PRICE_SIGNALS:
        raise typer.BadParameter(
            f"allowed: {', '.join(PRICE_SIGNALS)} (signals that need prices only); got {signal!r}.",
            param_hint="--signal",
        )
    start = _iso_date(start, "--start")
    end = _iso_date(end, "--end")
    if start >= end:
        raise typer.BadParameter("--start must be before --end", param_hint="--start")
    members = _read_universe(universe)
    tickers = members.tickers

    data, source, checks = _load_checked_prices(
        tickers, start, end, refresh=refresh, action="auditing"
    )

    report = audit_signal(
        PRICE_SIGNALS[signal](),
        data,
        top_k=top_k,
        n_trials=n_trials,
        n_permutations=permutations,
        seed=seed,
        universe=f"{universe.stem}: {', '.join(tickers)}",
        data_source=source.describe(),
        data_checks=checks,
        survivorship=members.survivorship,
    )
    _emit_report(report, out, f"{signal}_{universe.stem}")


def _read_universe(path: Path) -> Universe:
    try:
        return load_universe_file(path)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--universe") from exc


def _emit_report(report: AuditReport, out: Path | None, stem: str) -> None:
    """Print the summary and, with ``out``, write the report card as Markdown and JSON."""
    table = Table(title="Audit result")
    for column in _SUMMARY_COLUMNS:
        table.add_column(column)
    table.add_row(*_summary_row(report))
    console.print(table)
    for reason in report.reasons:
        console.print(f"  {reason}")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        md_path = out / f"{stem}.md"
        json_path = out / f"{stem}.json"
        md_path.write_text(report.to_markdown(), encoding="utf-8")
        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"\nReport card written to {md_path} and {json_path}")


# Sentiment models for ``audit-text --source edgar``. Tests replace entries to
# inject a fixture model.
TEXT_MODELS: dict[str, Callable[[], SentimentModel]] = {"finbert": FinBertModel}
TEXT_SOURCES = ("edgar", "reddit")
ARCTIC_AGGREGATES = Path("data/aggregates/arctic_shift")


@app.command("audit-text")
def audit_text(
    source: Annotated[str, typer.Option(help="Text source: edgar or reddit.")],
    universe: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False, help="Ticker file: one per line, # comments allowed."
        ),
    ],
    start: Annotated[str, typer.Option(help="First date, YYYY-MM-DD.")],
    end: Annotated[str, typer.Option(help="End date, YYYY-MM-DD (exclusive, as in yfinance).")],
    top_k: Annotated[int, typer.Option(min=1, help="Tickers held each day.")] = 3,
    permutations: Annotated[
        int, typer.Option(min=1, help="Shuffles for the permutation test.")
    ] = 500,
    seed: Annotated[int, typer.Option(help="Seed for the permutation test.")] = 0,
    n_trials: Annotated[
        int, typer.Option(min=1, help="Variants of this signal tried, for the deflated Sharpe.")
    ] = 1,
    out: Annotated[Path | None, typer.Option(help="Directory to write the report card to.")] = None,
    refresh: Annotated[
        bool, typer.Option(help="Download prices again instead of using the cache.")
    ] = False,
    model: Annotated[str, typer.Option(help="edgar: sentiment model (finbert).")] = "finbert",
    max_words: Annotated[
        int, typer.Option(min=1, help="edgar: words per chunk a filing is scored in.")
    ] = 300,
    carry_sessions: Annotated[
        int, typer.Option(min=0, help="edgar: sessions a filing keeps counting after its own.")
    ] = 0,
    halflife: Annotated[
        float, typer.Option(min=0.01, help="edgar: half-life in sessions of a carried filing.")
    ] = 1.0,
    window: Annotated[
        int, typer.Option(min=1, help="reddit: trailing sessions for normal attention.")
    ] = DEFAULT_WINDOW,
    subreddits: Annotated[
        str | None,
        typer.Option(help="reddit: subreddit set to use, e.g. stocks,investing (if several)."),
    ] = None,
    aggregates: Annotated[
        Path, typer.Option(help="reddit: directory of Arctic Shift aggregates.")
    ] = ARCTIC_AGGREGATES,
) -> None:
    """Audit a text signal (EDGAR 8-K sentiment or Reddit attention) built from local data.

    Reads only what earlier commands cached: `make edgar-8k` (EDGAR filings) or
    `make arctic-reddit` (Reddit aggregates). If that data or the model is
    missing, prints SKIPPED with what to run first and exits 0.
    """
    if source not in TEXT_SOURCES:
        raise typer.BadParameter(
            f"allowed: {', '.join(TEXT_SOURCES)}; got {source!r}.", param_hint="--source"
        )
    if source == "edgar" and model not in TEXT_MODELS:
        raise typer.BadParameter(
            f"allowed: {', '.join(TEXT_MODELS)}; got {model!r}.", param_hint="--model"
        )
    start = _iso_date(start, "--start")
    end = _iso_date(end, "--end")
    if start >= end:
        raise typer.BadParameter("--start must be before --end", param_hint="--start")
    members = _read_universe(universe)
    tickers = members.tickers
    data_dir = get_settings().data_dir
    fetch_hint = f"UNIVERSE={universe} START={start} END={end}"

    signal: Signal
    text_checks: list[str]
    if source == "edgar":
        loaded = load_edgar_documents(data_dir, tickers)
        if loaded is not None and loaded.documents.empty and loaded.missing_text:
            console.print(
                f"[bold red]The EDGAR index lists {len(loaded.missing_text)} filings for this "
                f"universe but none has its cached text under {data_dir}/edgar.[/bold red] "
                f"The cache is incomplete; rerun `make edgar-8k {fetch_hint}`."
            )
            raise typer.Exit(code=1)
        if loaded is None or loaded.documents.empty:
            where = "no EDGAR cache index" if loaded is None else "no cached filings for it"
            console.print(
                f"SKIPPED: {where} under {data_dir}/edgar for this universe. "
                f"Run `make edgar-8k {fetch_hint}` first (needs SEC_USER_AGENT)."
            )
            return
        try:
            instance = TEXT_MODELS[model]()
        except ModelUnavailable as exc:
            console.print(f"SKIPPED {model}: {exc.reason}")
            return
        cached = DiskCachedModel(instance, data_dir / "sentiment_scores")
        signal = EdgarSentimentSignal(
            cached, max_words=max_words, carry_sessions=carry_sessions, halflife=halflife
        )
        documents = PointInTimeStore(loaded.documents)
        text_checks = loaded.describe()
        data_source_note = f"SEC EDGAR 8-K filings (cached), scored by {instance.model_id}"
    else:
        files = read_aggregate_files(aggregates)
        if not files:
            console.print(
                f"SKIPPED: no Arctic Shift aggregates in {aggregates}. Run `make arctic-reddit "
                f"ARCTIC_UNIVERSE={universe} ARCTIC_START={start} ARCTIC_END={end}` first."
            )
            return
        try:
            merged = merge_aggregates(files, tickers, subreddits)
        except ValueError as exc:
            console.print(f"[bold red]Cannot use the Reddit aggregates:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
        in_range = merged.sessions[
            (merged.sessions >= pd.Timestamp(start)) & (merged.sessions < pd.Timestamp(end))
        ]
        if len(in_range) == 0:
            console.print(
                f"SKIPPED: the aggregates in {aggregates} cover no complete session from "
                f"{start} to {end}. Run `make arctic-reddit ARCTIC_UNIVERSE={universe} "
                f"ARCTIC_START={start} ARCTIC_END={end}` first."
            )
            return
        signal = RedditAttentionSignal(window=window)
        documents = attention_store(merged)
        text_checks = [
            f"Reddit aggregates: r/{merged.subreddits.replace('-', ', r/')} "
            f"from {len(merged.files)} file(s)",
            f"Complete sessions covered in the audit period: {len(in_range)} "
            f"({in_range[0]:%Y-%m-%d} to {in_range[-1]:%Y-%m-%d}); other sessions score NaN",
        ]
        data_source_note = "Arctic Shift Reddit archive (ticker-level aggregates)"

    prices, price_source, checks = _load_checked_prices(
        tickers, start, end, refresh=refresh, action="auditing"
    )
    data = MarketData(opens=prices.opens, closes=prices.closes, documents=documents)
    if isinstance(signal, EdgarSentimentSignal):
        signal.compute(data)  # scores every filing once; the audit reuses the scores
        stats = signal.last_stats
        assert stats is not None
        text_checks.append(
            f"Filings scored: {stats.scored}; failed: {stats.failed}; left out because "
            f"accepted on or before the model's training cutoff: {stats.excluded_before_cutoff}"
        )
    for line in text_checks:
        console.print(f"  {line}")

    report = audit_signal(
        signal,
        data,
        top_k=top_k,
        n_trials=n_trials,
        n_permutations=permutations,
        seed=seed,
        universe=f"{universe.stem}: {', '.join(tickers)}",
        data_source=f"{price_source.describe()}; text: {data_source_note}",
        data_checks=[*checks, *text_checks],
        survivorship=members.survivorship,
    )
    _emit_report(report, out, f"{signal.name}_{universe.stem}")


LEAK_SUITE_SEED = 7


@app.command("leak-suite")
def leak_suite(
    seed: Annotated[int, typer.Option(help="Seed for the synthetic market.")] = LEAK_SUITE_SEED,
) -> None:
    """Run the leak check on signals whose leak status is known in advance."""
    rows = run_leak_suite(synthetic_market(seed=seed))

    table = Table(title="Planted-leak suite")
    for column in ("Signal", "Has a leak", "Flagged", "Past scores changed", "Correct"):
        table.add_column(column)
    for row in rows:
        table.add_row(
            row.signal,
            "yes" if row.has_leak else "no",
            "yes" if row.flagged else "no",
            str(row.mismatched_cells),
            "[green]yes[/green]" if row.correct else "[bold red]NO[/bold red]",
        )
    console.print(table)

    summary = summarize_leak_suite(rows)
    console.print(leak_suite_line(summary))
    if not summary.passed:
        raise typer.Exit(code=1)


def _csv_numbers(value: str, option: str, kind: type[int] | type[float]) -> list[float]:
    try:
        items = [kind(part) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise typer.BadParameter(f"{option} must be comma-separated numbers") from exc
    if not items:
        raise typer.BadParameter(f"{option} needs at least one value")
    return [float(x) for x in items]


@app.command("power-study")
def power_study(
    seed: Annotated[int, typer.Option(help="Study seed; every run's seeds derive from it.")] = 0,
    runs: Annotated[int, typer.Option(help="Synthetic markets per grid cell.")] = 30,
    permutations: Annotated[int, typer.Option(help="Shuffles per permutation test.")] = 200,
    sessions: Annotated[
        int, typer.Option(help="Sessions per synthetic market.")
    ] = REAL_AUDIT_SESSIONS,
    sizes: Annotated[str, typer.Option(help="Comma-separated universe sizes.")] = ",".join(
        str(n) for n in DEFAULT_UNIVERSE_SIZES
    ),
    ics: Annotated[str, typer.Option(help="Comma-separated planted ICs, in [0, 1).")] = ",".join(
        f"{x:g}" for x in DEFAULT_PLANTED_ICS
    ),
    workers: Annotated[int, typer.Option(help="Worker processes; 1 runs in this process.")] = max(
        1, (os.cpu_count() or 2) - 1
    ),
    out: Annotated[Path, typer.Option(help="Directory for the JSON and markdown.")] = Path(
        "reports/power"
    ),
    persistence: Annotated[
        float,
        typer.Option(help="AR(1) persistence of the planted factor; higher means less turnover."),
    ] = FactorMarketParams().persistence,
    name: Annotated[
        str, typer.Option(help="File name, without extension, of the two outputs.")
    ] = "power_study",
) -> None:
    """Measure how large a planted edge must be for the audit to report EDGE_SURVIVES."""
    if workers < 1:
        raise typer.BadParameter("--workers must be at least 1")
    if not re.fullmatch(r"\w+", name):
        raise typer.BadParameter("--name must be letters, digits and underscores only")
    size_list = [int(n) for n in _csv_numbers(sizes, "--sizes", int)]
    ic_list = _csv_numbers(ics, "--ics", float)
    try:
        config = PowerConfig(
            seed=seed,
            runs=runs,
            n_permutations=permutations,
            n_sessions=sessions,
            universe_sizes=size_list,
            planted_ics=ic_list,
            market=FactorMarketParams(persistence=persistence),
        )
    except ValidationError as error:
        raise typer.BadParameter("; ".join(e["msg"] for e in error.errors())) from error
    total = len(config.universe_sizes) * len(config.planted_ics) * config.runs
    console.print(
        f"[dim]Synthetic data with a planted edge. {total} audits on {workers} "
        "worker(s). These results say nothing about real markets.[/dim]"
    )
    started = time.monotonic()
    step = max(1, total // 20)

    def progress(done: int, of: int) -> None:
        if done % step == 0 or done == of:
            console.print(f"  {done}/{of} audits ({time.monotonic() - started:.0f}s)")

    if workers == 1:
        study = run_power_study(config, progress=progress)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            study = run_power_study(
                config,
                map_fn=lambda fn, tasks: pool.map(fn, tasks, chunksize=1),
                progress=progress,
            )

    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / f"{name}.json", out / f"{name}.md"
    json_path.write_text(study.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(study.to_markdown(), encoding="utf-8")
    console.print(f"Finished in {time.monotonic() - started:.0f}s.")
    for n, ic in study.minimum_detectable_ic.items():
        found = "not reached in grid" if ic is None else f"planted IC {ic:.4f}"
        console.print(f"  Minimum detectable edge, {n} tickers: {found}")
    console.print(f"Written to {md_path} and {json_path}")


# Calendar days of prices downloaded before ``as_of`` when recording. Enough for
# the longest lookback among PRICE_SIGNALS (momentum_6m: 126 sessions, about 183
# calendar days) with room for holidays. A test checks it stays long enough.
RECORD_HISTORY_DAYS = 220
# Calendar days of prices downloaded before the earliest entry being scored, so
# the session before it (which sets turnover) is always included.
SCORE_HISTORY_DAYS = 10


def _now() -> dt.datetime:
    """The current time in UTC. Tests replace this."""
    return dt.datetime.now(dt.UTC)


def _verified_ledger(path: Path) -> Ledger:
    ledger = Ledger(path)
    try:
        ledger.verify()
    except LedgerError as error:
        console.print(f"[bold red]Ledger verification failed:[/bold red] {error}")
        raise typer.Exit(code=1) from error
    return ledger


def _sleep(seconds: float) -> None:
    """Sleep. Tests replace this."""
    time.sleep(seconds)


@ledger_app.command("wait-for-close")
def ledger_wait_for_close(
    max_wait_minutes: Annotated[
        int, typer.Option(min=0, help="Wait only if the record window opens within this.")
    ] = 330,
    after_close_minutes: Annotated[
        int, typer.Option(min=0, help="Minutes after the close before recording.")
    ] = 45,
) -> None:
    """Sleep until today's session can be recorded, if that is soon.

    GitHub runs scheduled jobs hours late or not at all, so the ledger job also
    starts earlier in the day: a run that lands before the close waits here
    (GitHub jobs may run for up to six hours) instead of finding nothing new.
    Always exits 0; ``ledger record`` decides what, if anything, to record.
    """
    now = _now()
    wait = seconds_until_recordable(
        now,
        after_close=dt.timedelta(minutes=after_close_minutes),
        max_wait=dt.timedelta(minutes=max_wait_minutes),
    )
    if wait <= 0:
        console.print("No wait: recording can proceed now.")
        return
    console.print(
        f"Waiting {wait / 60:.0f} minutes for today's close (+{after_close_minutes} min)."
    )
    _sleep(wait)


@ledger_app.command("record")
def ledger_record(
    signal: Annotated[str, typer.Option(help=f"Signal to record: {', '.join(PRICE_SIGNALS)}.")],
    universe: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False, help="Ticker file: one per line, # comments allowed."
        ),
    ],
    top_k: Annotated[int, typer.Option(min=1, help="Tickers the prediction holds.")] = 3,
    ledger: Annotated[
        Path | None, typer.Option(help="Ledger file. Defaults to the configured path.")
    ] = None,
) -> None:
    """Record the latest scores of a price-only signal, before the next session opens.

    Uses the latest completed NYSE session as ``as_of``. Exits 0 without
    writing if that session is already recorded or its price bar is not
    available yet.
    """
    if signal not in PRICE_SIGNALS:
        raise typer.BadParameter(
            f"allowed: {', '.join(PRICE_SIGNALS)} (signals that need prices only); got {signal!r}.",
            param_hint="--signal",
        )
    try:
        tickers = load_universe(universe)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--universe") from exc
    name = universe.stem
    path = ledger or get_settings().ledger_path

    now = _now()
    today = now.astimezone(NEW_YORK).date()
    as_of = last_completed_session(now)
    if not is_session(today):
        console.print(f"{today} is not an NYSE session. Last completed session: {as_of}.")

    book = _verified_ledger(path)
    existing = book.find(signal, name, as_of)
    if existing is not None:
        console.print(
            f"Already recorded: {signal} on {name} as of {as_of} (entry {existing.seq}). "
            "Nothing appended."
        )
        return
    deadline = prediction_deadline(as_of)
    if now >= deadline:
        console.print(
            f"[bold red]Too late to record {as_of}:[/bold red] predictions closed at "
            f"{deadline:%Y-%m-%d %H:%M} UTC. Run again after today's close."
        )
        raise typer.Exit(code=1)

    start = (as_of - dt.timedelta(days=RECORD_HISTORY_DAYS)).isoformat()
    end = (as_of + dt.timedelta(days=1)).isoformat()  # exclusive
    data, source, _ = _load_checked_prices(tickers, start, end, refresh=True, action="recording")

    latest = data.dates[-1].date()
    if latest != as_of:
        console.print(
            f"Latest price bar is {latest}, not the last completed session {as_of}. "
            "The data is not available yet; nothing recorded."
        )
        return

    # The signal sees only data up to as_of; this row is its prediction.
    row = align_scores(PRICE_SIGNALS[signal]().compute(data), data).iloc[-1]
    values = {str(t): float(v) for t, v in zip(row.index, row.to_numpy(), strict=True)}
    scores = {t: v for t, v in values.items() if math.isfinite(v)}
    no_opinion = [t for t in values if t not in scores]
    if not scores:
        console.print(f"[bold red]{signal} has no score for any ticker on {as_of}.[/bold red]")
        raise typer.Exit(code=1)
    if no_opinion:
        console.print(f"No score (no opinion) for: {', '.join(no_opinion)}")

    try:
        entry = book.append(signal, as_of, scores, made_at=_now(), universe=name, top_k=top_k)
    except LedgerError as error:
        console.print(f"[bold red]Not recorded:[/bold red] {error}")
        raise typer.Exit(code=1) from error
    console.print(
        f"[green]Recorded[/green] {signal} on {name} as of {as_of}, top {top_k}: "
        f"entry {entry.seq}, hash {entry.hash[:12]}. Prices sha256 {source.sha256[:12]}."
    )


@ledger_app.command("score")
def ledger_score(
    ledger: Annotated[
        Path | None, typer.Option(help="Ledger file. Defaults to the configured path.")
    ] = None,
    outcomes: Annotated[
        Path | None, typer.Option(help="Outcomes file. Defaults to the configured path.")
    ] = None,
) -> None:
    """Append the realised return of every entry whose holding period has ended.

    Each entry is bought at the open of the session after ``as_of`` and sold at
    the following session's open. Predictions are never edited; outcomes go to
    their own hash-chained file.
    """
    settings = get_settings()
    ledger_path = ledger or settings.ledger_path
    outcomes_path = outcomes or settings.outcomes_path
    if not ledger_path.exists():
        console.print(f"No ledger at {ledger_path}; nothing to score.")
        return
    entries = _verified_ledger(ledger_path).entries()
    log = OutcomeLog(outcomes_path)
    try:
        log.verify(entries)
    except LedgerError as error:
        console.print(f"[bold red]Outcome verification failed:[/bold red] {error}")
        raise typer.Exit(code=1) from error

    scored_seqs = log.scored_seqs()
    now = _now()
    due = due_entries(entries, scored_seqs, now)
    waiting = len(entries) - len(scored_seqs) - len(due)
    if not due:
        console.print(
            f"Nothing to score: {len(scored_seqs)} scored, {waiting} still in their holding period."
        )
        return

    by_seq = {e.seq: e for e in entries}
    due_signals = {(by_seq[s].signal, by_seq[s].universe) for s in due}
    tickers = sorted(
        {t for e in entries if (e.signal, e.universe) in due_signals for t in e.scores}
    )
    first = min(by_seq[s].as_of for s in due)
    last_exit = max(holding_window(by_seq[s].as_of)[1] for s in due)
    start = (first - dt.timedelta(days=SCORE_HISTORY_DAYS)).isoformat()
    end = (last_exit + dt.timedelta(days=1)).isoformat()  # exclusive
    data, source, _ = _load_checked_prices(tickers, start, end, refresh=True, action="scoring")

    try:
        run = score_entries(entries, due, data, now)
        written = [log.append(s, source.describe(), entries, made_at=_now()) for s in run.scored]
    except LedgerError as error:
        console.print(f"[bold red]Scoring failed:[/bold red] {error}")
        raise typer.Exit(code=1) from error

    if written:
        table = Table(title="Outcomes appended")
        for column in (
            "Entry",
            "Signal",
            "As of",
            "Held",
            "Gross",
            f"Net @{OUTCOME_COST_BPS:g}bps",
        ):
            table.add_column(column)
        for outcome in written:
            table.add_row(
                str(outcome.entry_seq),
                f"{outcome.signal} ({outcome.universe})",
                str(outcome.as_of),
                f"{outcome.entered} to {outcome.exited} open",
                f"{outcome.gross_return:+.4%}",
                f"{outcome.net_return:+.4%}",
            )
        console.print(table)
    console.print(f"Scored {len(written)} entries; {len(run.pending) + waiting} pending.")
    for skipped in run.pending:
        console.print(f"  pending: entry {skipped.entry.seq}: {skipped.reason}")
    if run.failed:
        console.print(f"[bold red]{len(run.failed)} entries could not be scored:[/bold red]")
        for skipped in run.failed:
            console.print(f"  entry {skipped.entry.seq} ({skipped.entry.as_of}): {skipped.reason}")
        raise typer.Exit(code=1)


_MAX_MISSED_SHOWN = 10


def _print_coverage(book: Ledger) -> None:
    """Informational only: a missed session is a fact, not tampering."""
    for row in coverage(book.entries(), _now()):
        label = f"{row.signal} ({row.universe or 'no universe'})"
        console.print(
            f"Coverage {label}: {row.recorded}/{row.sessions} sessions recorded "
            f"({row.first} to {row.last})."
        )
        if row.missed:
            shown = ", ".join(d.isoformat() for d in row.missed[:_MAX_MISSED_SHOWN])
            more = len(row.missed) - _MAX_MISSED_SHOWN
            extra = f" and {more} more" if more > 0 else ""
            console.print(f"  Missed {len(row.missed)}: {shown}{extra}")


@ledger_app.command("verify")
def ledger_verify(
    path: Annotated[
        Path | None, typer.Argument(help="Ledger file. Defaults to the configured path.")
    ] = None,
    outcomes: Annotated[
        Path | None,
        typer.Option(
            help="Outcomes file to check against the ledger. Defaults to the configured "
            "path when the ledger is the configured one."
        ),
    ] = None,
) -> None:
    """Check that no ledger entry or outcome has been altered, removed or back-dated."""
    settings = get_settings()
    target = path or settings.ledger_path
    if not target.exists():
        console.print(f"No ledger at {target}.")
        raise typer.Exit(code=1)
    try:
        count = Ledger(target).verify()
    except LedgerError as error:
        console.print(f"[bold red]Ledger verification failed:[/bold red] {error}")
        raise typer.Exit(code=1) from error
    console.print(f"[green]Ledger intact:[/green] {count} entries verified.")
    _print_coverage(Ledger(target))

    outcomes_path = outcomes or (settings.outcomes_path if path is None else None)
    if outcomes_path is None:
        console.print("Outcomes not checked (pass --outcomes to check them).")
        return
    if not outcomes_path.exists():
        if outcomes is not None:
            console.print(f"No outcomes file at {outcomes_path}.")
            raise typer.Exit(code=1)
        console.print(f"No outcomes at {outcomes_path} yet.")
        return
    try:
        scored = OutcomeLog(outcomes_path).verify(Ledger(target).entries())
    except LedgerError as error:
        console.print(f"[bold red]Outcome verification failed:[/bold red] {error}")
        raise typer.Exit(code=1) from error
    console.print(f"[green]Outcomes intact:[/green] {scored} outcomes verified.")


@collect_app.command("reddit")
def collect_reddit(
    universe: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False, help="Tickers to tag: one per line, # comments allowed."
        ),
    ],
) -> None:
    """Discover new posts and re-snapshot tracked ones through the official Reddit API.

    Stores post ids, timestamps, engagement counts and tickers only, never text.
    Without credentials it skips and says so.
    """
    try:
        tickers = load_universe(universe)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--universe") from exc
    summary = collect_from_settings(get_settings(), tickers)
    if summary.skipped:
        console.print(f"[yellow]{summary.describe()}[/yellow]")
        return
    console.print(summary.describe())


@app.command("edgar-fetch")
def edgar_fetch(
    universe: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False, help="Tickers: one per line, # comments allowed."
        ),
    ],
    start: Annotated[str, typer.Option(help="First filing date, YYYY-MM-DD.")],
    end: Annotated[str, typer.Option(help="Last filing date, YYYY-MM-DD.")],
    max_filings: Annotated[
        int | None, typer.Option(min=1, help="Stop after this many filings in total.")
    ] = None,
) -> None:
    """Download 8-K filings from SEC EDGAR into data/cache/edgar (gitignored).

    The SEC requires a declared name and contact email: set SEC_USER_AGENT.
    Without it this skips and says so.
    """
    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not user_agent:
        console.print(
            "[yellow]SKIPPED: set SEC_USER_AGENT to your name and contact email "
            '(e.g. "Your Name you@example.com"); the SEC requires it. Nothing was fetched.[/yellow]'
        )
        return
    try:
        tickers = load_universe(universe)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--universe") from exc
    first = dt.date.fromisoformat(_iso_date(start, "--start"))
    last = dt.date.fromisoformat(_iso_date(end, "--end"))
    client = EdgarClient(user_agent)
    try:
        summary = fetch_8k_filings(
            client, tickers, first, last, get_settings().data_dir, max_filings=max_filings
        )
    finally:
        client.close()
    console.print(summary.describe(), markup=False)
    if summary.failed:
        raise typer.Exit(code=1)


# Sentiment models for ``eval-sentiment``, keyed by --model. Each factory takes
# the --claude-model value. Tests replace entries to inject a fixture model.
SENTIMENT_MODELS: dict[str, Callable[[str], SentimentModel]] = {
    "finbert": lambda _claude_model: FinBertModel(),
    "claude": lambda claude_model: ClaudeModel(claude_model),
}
# Models that are billed per call; they need --yes after the estimate is shown.
PAID_SENTIMENT_MODELS = frozenset({"claude"})


@app.command("eval-sentiment")
def eval_sentiment(
    labelled: Annotated[
        Path,
        typer.Option(
            dir_okay=False,
            help="Labelled set: .csv with text,label columns or .jsonl with text/label keys. "
            "Intended set: Financial PhraseBank (Malo et al. 2014, CC BY-NC-SA 3.0), which "
            "you obtain yourself; this repository does not ship or download it.",
        ),
    ],
    model: Annotated[str, typer.Option(help="Model to evaluate: finbert or claude.")],
    claude_model: Annotated[
        str, typer.Option(help=f"Claude model id: {', '.join(MODEL_CARDS)}.")
    ] = DEFAULT_CLAUDE_MODEL,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Evaluate a seeded random sample of N documents.")
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed for --limit sampling.")] = 0,
    out: Annotated[Path, typer.Option(help="Directory to write the eval report to.")] = Path(
        "reports/sentiment"
    ),
    yes: Annotated[
        bool, typer.Option("--yes", help="Confirm a paid run after the cost estimate.")
    ] = False,
    labelled_set_id: Annotated[
        str | None,
        typer.Option(
            help="Name of the labelled set, checked against the sets the model was trained "
            "on (default: the file name without extension, e.g. financial_phrasebank).",
        ),
    ] = None,
) -> None:
    """Accuracy, macro-F1, latency and cost of a sentiment model on a labelled set.

    A missing labelled set or an unavailable model (dependency or credentials
    missing) is skipped with a message and exit code 0; no report is written.
    FinBERT runs locally (first use downloads its weights). Claude is billed
    per call: the estimated cost is printed and the run needs --yes.
    """
    if model not in SENTIMENT_MODELS:
        raise typer.BadParameter(
            f"allowed: {', '.join(SENTIMENT_MODELS)}; got {model!r}.", param_hint="--model"
        )
    if model == "claude" and claude_model not in MODEL_CARDS:
        raise typer.BadParameter(
            f"allowed: {', '.join(MODEL_CARDS)}; got {claude_model!r}.",
            param_hint="--claude-model",
        )
    if not labelled.is_file():
        console.print(f"SKIPPED: labelled set not found at {labelled}; see README")
        return
    try:
        docs = load_labelled(labelled)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--labelled") from exc
    docs = sample_docs(docs, limit, np.random.default_rng(seed))
    texts = [d.text for d in docs]
    label = claude_model if model == "claude" else model

    try:
        instance = SENTIMENT_MODELS[model](claude_model)
    except ModelUnavailable as exc:
        console.print(f"SKIPPED {label}: {exc.reason}")
        return

    estimate = instance.estimate_cost_usd(texts)
    console.print(
        f"{label} ({instance.model_id}) on {len(texts)} documents from {labelled}. "
        f"Estimated cost: ${estimate:.4f}"
    )
    if (model in PAID_SENTIMENT_MODELS or estimate > 0) and not yes:
        console.print("Not run: pass --yes to make the paid calls.")
        return

    started = time.perf_counter()
    try:
        results = instance.predict(texts)
    except ModelUnavailable as exc:
        console.print(f"SKIPPED {label}: {exc.reason}")
        return
    except Exception:
        # A paid run that fails partway has still been billed: say how much
        # before the error propagates. Nothing is written as a result.
        console.print(
            f"[bold red]{label} failed after {time.perf_counter() - started:.1f}s.[/bold red] "
            f"Spend so far: ${instance.cost_usd:.4f}. "
            f"API errors: {getattr(instance, 'api_errors', {}) or 'none recorded'}. "
            "No report written."
        )
        raise
    elapsed = time.perf_counter() - started

    set_id = labelled_set_id or labelled.stem
    caveats = []
    if set_id in getattr(instance, "trained_on", ()):
        caveats.append(
            f"{instance.model_id} was fine-tuned on this labelled set ({set_id}), so these "
            "scores are in-sample: they overstate how the model does on text it has not seen."
        )
    result = evaluate(
        [d.label for d in docs],
        results,
        caveats=caveats,
        model_name=label,
        model_id=instance.model_id,
        labelled_set=labelled.name,
        elapsed_seconds=elapsed,
        cost_usd=instance.cost_usd,
        seed=seed if limit is not None else None,
        limit=limit,
    )
    console.print(
        f"Accuracy {result.accuracy:.4f}, macro-F1 {result.macro_f1:.4f}, "
        f"failed {result.n_failed}/{result.n_docs}, "
        f"{result.seconds_per_1k_docs:.2f} s per 1k docs, "
        f"${result.cost_per_1k_docs_usd:.4f} per 1k docs (total ${result.cost_usd:.4f})."
    )
    out.mkdir(parents=True, exist_ok=True)
    stem = f"sentiment_eval_{label}"
    (out / f"{stem}.md").write_text(result.to_markdown(), encoding="utf-8")
    (out / f"{stem}.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    for caveat in caveats:
        console.print(f"[bold yellow]Caveat:[/bold yellow] {caveat}")
    console.print(f"Eval written to {out / stem}.md and .json")


@app.command("fetch-phrasebank")
def fetch_phrasebank(
    out: Annotated[Path, typer.Option(help="CSV to write.")] = Path(
        "data/labelled/financial_phrasebank.csv"
    ),
    subset: Annotated[
        str, typer.Option(help="Annotator agreement subset: all, 75, 66 or 50.")
    ] = "all",
    cache: Annotated[Path, typer.Option(help="Where the original zip is kept.")] = Path(
        "data/labelled/raw"
    ),
) -> None:
    """Download Financial PhraseBank (CC BY-NC-SA 3.0) and write it as text,label CSV.

    Needs the sentiment dependency group. The data is non-commercial and is kept
    in gitignored folders; it is never committed.
    """
    try:
        zip_path = download_zip(cache)
    except RuntimeError as exc:
        console.print(f"SKIPPED: {exc}")
        return
    rows = read_subset(zip_path, subset)
    write_csv(rows, out)
    counts = {
        label: sum(1 for _, lab in rows if lab == label)
        for label in ("positive", "negative", "neutral")
    }
    console.print(f"Wrote {len(rows)} sentences ({subset} agreement) to {out}: {counts}")


@app.command("arctic-fetch")
def arctic_fetch(
    subreddits: Annotated[str, typer.Option(help="Comma-separated, e.g. stocks,investing.")],
    universe: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Tickers to tag, one per line.")
    ],
    start: Annotated[str, typer.Option(help="First day (UTC), YYYY-MM-DD.")],
    end: Annotated[str, typer.Option(help="Day to stop before (UTC, exclusive), YYYY-MM-DD.")],
    max_requests: Annotated[
        int | None, typer.Option(min=1, help="Stop after this many HTTP requests.")
    ] = None,
    comments: Annotated[bool, typer.Option(help="Also count ticker mentions in comments.")] = False,
    out: Annotated[Path, typer.Option(help="Aggregate output directory.")] = Path(
        "data/aggregates/arctic_shift"
    ),
    cache: Annotated[Path, typer.Option(help="Gitignored raw response cache.")] = Path(
        "data/cache/arctic_shift"
    ),
) -> None:
    """Historical Reddit posts from the Arctic Shift community archive, as daily ticker aggregates.

    Not Reddit's official API; no stated licence; availability is not guaranteed.
    Raw text is cached only under gitignored data/cache. Only ticker-level
    aggregates (posts and distinct authors per session) are written.
    """
    try:
        tickers = load_universe(universe)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--universe") from exc
    first = pd.Timestamp(_iso_date(start, "--start"), tz="UTC")
    last = pd.Timestamp(_iso_date(end, "--end"), tz="UTC")
    if last <= first:
        raise typer.BadParameter("--end must be after --start")
    names = [s.strip() for s in subreddits.split(",") if s.strip()]
    if not names:
        raise typer.BadParameter("no subreddits given", param_hint="--subreddits")
    result = fetch_aggregates(
        names,
        tickers,
        first,
        last,
        out_dir=out,
        cache_dir=cache,
        include_comments=comments,
        max_requests=max_requests,
    )
    stats = result.stats
    console.print(
        f"requests={stats.requests} cache_hits={stats.cache_hits} "
        f"rate_limited={stats.rate_limited} failed_requests={stats.failed_requests} "
        f"narrowed={stats.timeouts_narrowed} tie_overflows={stats.tie_overflows}\n"
        f"posts={result.posts} posts_with_ticker={result.posts_with_ticker} "
        f"sessions_covered={result.sessions}\n"
        + (f"wrote {result.path}" if result.path else "incomplete fetch: no aggregate file written")
    )
    if stats.budget_exhausted:
        console.print("[yellow]Request budget used up: the range is incomplete.[/yellow]")
    for sub, lo, hi in stats.failed_windows:
        console.print(
            f"[red]not fetched:[/red] r/{sub} {pd.Timestamp(lo, unit='s', tz='UTC')} "
            f"to {pd.Timestamp(hi, unit='s', tz='UTC')}"
        )
    if stats.failed_windows or stats.budget_exhausted:
        raise typer.Exit(code=1)


@site_app.command("build")
def site_build(
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("_site"),
    reports: Annotated[Path, typer.Option(help="Directory of report JSON files.")] = Path(
        "reports"
    ),
    records: Annotated[Path, typer.Option(help="Directory with the ledger and outcomes.")] = Path(
        "records"
    ),
    source_commit: Annotated[
        str | None, typer.Option(help="Commit SHA the site is built from.")
    ] = None,
    repo_url: Annotated[str, typer.Option(help="Repository URL for links.")] = (
        "https://github.com/fyzahm3/market-sentiment-intelligence"
    ),
    now: Annotated[
        dt.datetime | None,
        typer.Option(help="Build time (UTC, ISO 8601). For reproducible builds."),
    ] = None,
) -> None:
    """Generate the static site from committed reports and records.

    A failed hash-chain verification still writes the site, with the failure
    shown on it, and prints a warning. Exit code stays 0.
    """
    stamp = dt.datetime.now(dt.UTC) if now is None else now
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=dt.UTC)
    result = build_site(
        out=out,
        reports_dir=reports,
        records_dir=records,
        now=stamp,
        repo_url=repo_url,
        source_commit=source_commit,
    )
    console.print(f"Site written to {out} ({len(result.files)} files).")
    for label, check in (
        ("Ledger", result.ledger_verification),
        ("Outcomes", result.outcomes_verification),
    ):
        if not check.ok:
            console.print(f"[bold red]{label} verification FAILED:[/bold red] {check.message}")


@app.command("readme")
def readme(
    check: Annotated[
        bool, typer.Option("--check", help="Write nothing; exit 1 if the block is stale.")
    ] = False,
    readme_path: Annotated[Path, typer.Option("--readme", help="README to update.")] = Path(
        "README.md"
    ),
    reports: Annotated[Path, typer.Option(help="Directory of report JSON files.")] = Path(
        "reports"
    ),
    site_url: Annotated[str, typer.Option(help="Public site URL to link.")] = DEFAULT_SITE_URL,
) -> None:
    """Regenerate the results block of the README from report cards and the leak suite."""
    old = readme_path.read_text(encoding="utf-8")
    block = render_results_block(
        load_reports(reports),
        run_leak_suite(synthetic_market(seed=LEAK_SUITE_SEED)),
        site_url=site_url,
        reports_dir=Path(os.path.relpath(reports, readme_path.parent)).as_posix(),
    )
    try:
        new = replace_results_block(old, block)
    except ReadmeMarkerError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    if check:
        if new != old:
            diff = difflib.unified_diff(
                old.splitlines(),
                new.splitlines(),
                "README.md (current)",
                "README.md (generated)",
                lineterm="",
            )
            typer.echo("\n".join(diff))
            console.print(
                "[bold red]README results block is out of date: run `make readme`[/bold red]"
            )
            raise typer.Exit(code=1)
        console.print("README results block is up to date.")
        return
    if new == old:
        console.print("README results block already up to date.")
        return
    readme_path.write_text(new, encoding="utf-8")
    console.print(f"Wrote results block to {readme_path}.")


@app.command("integrity")
def integrity(
    root: Annotated[
        Path, typer.Option(help="Repository root holding reports/, records/ and docs/.")
    ] = Path("."),
) -> None:
    """Fail if a committed result could have been hand-edited or produced out of order."""
    results = run_integrity(root)
    for check in results:
        if check.passed:
            detail = f" ({'; '.join(check.notes)})" if check.notes else ""
            console.print(f"[green]PASS[/green] {check.name}{detail}", highlight=False)
        else:
            console.print(f"[bold red]FAIL[/bold red] {check.name}", highlight=False)
            for problem in check.problems:
                console.print(f"  - {problem}", highlight=False, markup=False)
    failed = [c for c in results if not c.passed]
    if failed:
        console.print(f"[bold red]{len(failed)} of {len(results)} checks failed.[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"All {len(results)} checks passed.")


if __name__ == "__main__":
    app()
