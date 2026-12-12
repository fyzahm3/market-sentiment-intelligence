"""Render the public static site. Pure: takes loaded data, returns file contents.

Every number shown comes from the report JSON, the ledger or the outcomes file.
Only formatting, counting and one compounding of scored net returns happen here.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape

from signal_audit.audit.metrics import PerformanceSummary
from signal_audit.audit.report import AuditReport, Verdict
from signal_audit.ledger import Coverage, LedgerEntry, Outcome

DASH = "—"

CSS = """\
:root{color-scheme:light dark;--bg:#fff;--fg:#1a1a1a;--muted:#4a4a4a;--line:#c8c8c8;
--card:#f5f5f5;--link:#0b4fb3;--ok:#0a5c2b;--bad:#a30f0f;--warn:#7a4b00;--info:#14507a}
@media (prefers-color-scheme:dark){:root{--bg:#111315;--fg:#ececec;--muted:#b4b4b4;
--line:#3c4044;--card:#1b1e21;--link:#8ab8ff;--ok:#6fdc9a;--bad:#ff8a8a;--warn:#ffc266;
--info:#8fd0ff}}
*{box-sizing:border-box}
body{margin:0 auto;max-width:72rem;padding:1rem;background:var(--bg);color:var(--fg);
font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
a{color:var(--link)}
h1,h2,h3{line-height:1.25}
nav a{margin-right:1rem}
.notice{border:2px solid var(--line);background:var(--card);padding:.75rem 1rem;
border-radius:.4rem;margin:1rem 0}
.notice.fail{border-color:var(--bad);color:var(--bad);font-weight:600}
.notice.ok{border-color:var(--ok)}
.scroll{overflow-x:auto;margin:1rem 0}
table{border-collapse:collapse;width:100%;font-size:.9rem}
caption{text-align:left;font-weight:600;padding:.4rem 0}
th,td{border:1px solid var(--line);padding:.35rem .5rem;text-align:left;vertical-align:top}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
thead th{background:var(--card)}
.badge{display:inline-block;padding:.1rem .5rem;border:2px solid currentColor;
border-radius:.8rem;font-weight:700;font-size:.8rem;white-space:nowrap}
.v-LEAK_DETECTED{color:var(--bad)}.v-EDGE_SURVIVES{color:var(--ok)}
.v-NO_EDGE{color:var(--warn)}.v-INCONCLUSIVE{color:var(--info)}
code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.9em;word-break:break-all}
footer{margin-top:2rem;padding-top:1rem;border-top:1px solid var(--line);
color:var(--muted);font-size:.9rem}
"""

DATA_FILES_HELP = "Raw inputs are copied under data/ so you can re-check every hash."


@dataclass(frozen=True)
class Verification:
    """Result of verifying a hash chain. ``count`` is set when ``ok``."""

    ok: bool
    count: int = 0
    message: str | None = None


@dataclass(frozen=True)
class BuildInfo:
    now: dt.datetime
    repo_url: str
    source_commit: str | None = None


@dataclass(frozen=True)
class ReportInput:
    stem: str
    report: AuditReport
    has_markdown: bool


@dataclass(frozen=True)
class SiteData:
    reports: Sequence[ReportInput]
    entries: Sequence[LedgerEntry]
    outcomes: Sequence[Outcome]
    coverage: Sequence[Coverage]
    ledger_verification: Verification
    outcomes_verification: Verification
    data_files: Sequence[str]
    ledger_present: bool
    outcomes_present: bool


# ---------------------------------------------------------------- formatters


def fmt_pct(value: float | None) -> str:
    return DASH if value is None else f"{value * 100:.2f}%"


def fmt_num(value: float | None) -> str:
    return DASH if value is None else f"{value:.2f}"


def fmt_p(value: float | None) -> str:
    return DASH if value is None else f"{value:.3f}"


def fmt_bps(value: float) -> str:
    return f"{value:g}"


def fmt_date(value: dt.date | None) -> str:
    return DASH if value is None else value.isoformat()


def fmt_time(value: dt.datetime) -> str:
    return value.astimezone(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def universe_name(universe: str | None) -> str:
    if not universe:
        return DASH
    return universe.split(":", 1)[0]


def _e(value: object) -> str:
    return escape(str(value), quote=True)


def compounded_return(net_returns: Sequence[float]) -> float | None:
    """prod(1 + r) - 1, or None when there is nothing scored."""
    if not net_returns:
        return None
    return math.prod(1.0 + r for r in net_returns) - 1.0


def mean_return(net_returns: Sequence[float]) -> float | None:
    if not net_returns:
        return None
    return math.fsum(net_returns) / len(net_returns)


def top_picks(entry: LedgerEntry) -> list[tuple[str, float]]:
    """The top_k highest scores (ties by ticker); every score when top_k is missing."""
    ranked = sorted(entry.scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked if entry.top_k is None else ranked[: entry.top_k]


def _sorted_costs(report: AuditReport) -> list[tuple[str, PerformanceSummary]]:
    return sorted(report.performance_by_cost_bps.items(), key=lambda kv: float(kv[0]))


# ---------------------------------------------------------------- html parts


def _page(title: str, body: str, *, depth: int, info: BuildInfo, data: SiteData) -> str:
    root = "../" * depth
    commit = ""
    if info.source_commit:
        short = _e(info.source_commit[:7])
        commit = (
            f' Source commit <a href="{_e(info.repo_url)}/commit/{_e(info.source_commit)}">'
            f"<code>{short}</code></a>."
        )
    raw = " ".join(
        f'<a href="{root}data/{_e(name)}">{_e(name)}</a>' for name in sorted(data.data_files)
    )
    repo = _e(info.repo_url)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_e(title)}</title>\n"
        f'<link rel="stylesheet" href="{root}style.css">\n</head>\n<body>\n'
        "<header>\n<p><strong>Signal Audit Lab</strong></p>\n"
        f'<nav aria-label="Main"><a href="{root}index.html">Leaderboard</a>'
        f'<a href="{root}ledger.html">Forward ledger</a></nav>\n</header>\n'
        f"<main>\n{body}</main>\n"
        "<footer>\n"
        f"<p>Built {fmt_time(info.now)}.{commit} Evaluates signals. "
        "Not investment advice.</p>\n"
        f'<p><a href="{repo}">Repository</a> · <a href="{repo}/blob/main/docs/PRD.md">PRD</a> · '
        f'<a href="{repo}/blob/main/docs/SPEC.md">SPEC</a></p>\n'
        f"<p>Raw data: {raw or 'none'}</p>\n"
        "</footer>\n</body>\n</html>\n"
    )


def _badge(verdict: Verdict) -> str:
    return f'<span class="badge v-{_e(verdict.value)}">{_e(verdict.value)}</span>'


def _table(
    caption: str,
    headers: Sequence[tuple[str, bool]],
    rows: Sequence[Sequence[str]],
    numeric: Sequence[int] = (),
) -> str:
    """Rows hold ready-made HTML cells; ``numeric`` lists right-aligned columns."""

    def attr(i: int) -> str:
        return ' class="num"' if i in numeric else ""

    head = "".join(f'<th scope="col"{attr(i)}>{_e(h)}</th>' for i, (h, _) in enumerate(headers))
    body = "\n".join(
        "<tr>" + "".join(f"<td{attr(i)}>{cell}</td>" for i, cell in enumerate(row)) + "</tr>"
        for row in rows
    )
    return (
        f'<div class="scroll"><table>\n<caption>{_e(caption)}</caption>\n'
        f"<thead><tr>{head}</tr></thead>\n<tbody>\n{body}\n</tbody>\n</table></div>\n"
    )


def _verification_line(label: str, result: Verification, present: bool) -> str:
    if not present:
        return f'<p class="notice">{_e(label)}: none yet (file not found).</p>\n'
    if result.ok:
        return (
            f'<p class="notice ok">{_e(label)}: hash chain verified OK '
            f"({result.count} records).</p>\n"
        )
    return (
        f'<p class="notice fail" role="alert">{_e(label)}: verification FAILED. '
        f"{_e(result.message or 'unknown error')}</p>\n"
    )


def _count_scored(data: SiteData, signal: str, universe: str | None) -> list[float]:
    return [
        o.net_return
        for o in sorted(data.outcomes, key=lambda o: o.seq)
        if o.signal == signal and o.universe == universe
    ]


# ---------------------------------------------------------------- pages


def _index(data: SiteData, info: BuildInfo) -> str:
    cost_levels = sorted(
        {c for r in data.reports for c in r.report.performance_by_cost_bps}, key=float
    )
    parts = [
        "<h1>Signal Audit Lab</h1>\n",
        "<p>Tests whether news and social-media trading signals have a real edge, and keeps "
        "a tamper-evident forward record of predictions.</p>\n",
        '<p class="notice"><strong>Evaluates signals. Not investment advice.</strong></p>\n',
        "<h2>Leaderboard</h2>\n",
    ]
    if not data.reports:
        parts.append("<p>No audit reports yet.</p>\n")
    else:
        headers = [
            ("Signal", False),
            ("Universe", False),
            ("Period", False),
            ("Verdict", False),
            ("Permutation p", True),
            ("Deflated Sharpe", True),
            *[(f"Sharpe at {fmt_bps(float(c))} bps", True) for c in cost_levels],
            ("Buy-and-hold Sharpe", True),
            ("Report", False),
        ]
        rows = []
        for item in sorted(data.reports, key=lambda i: (i.report.signal, i.stem)):
            r = item.report
            sharpes = [
                fmt_num(r.performance_by_cost_bps[c].sharpe)
                if c in r.performance_by_cost_bps
                else DASH
                for c in cost_levels
            ]
            rows.append(
                [
                    _e(r.signal),
                    _e(universe_name(r.universe)),
                    f"{fmt_date(r.start)} to {fmt_date(r.end)}",
                    _badge(r.verdict),
                    fmt_p(r.permutation_p_value),
                    fmt_num(r.deflated_sharpe),
                    *sharpes,
                    fmt_num(r.buy_and_hold.sharpe),
                    f'<a href="reports/{_e(item.stem)}.html">report card</a>',
                ]
            )
        parts.append(
            _table("Audit verdict per signal", headers, rows, range(4, 7 + len(cost_levels)))
        )

    parts.append("<h2>Forward ledger</h2>\n")
    parts.append(
        "<p>Forward results carry no verdict. "
        f"{len(data.outcomes)} holding period(s) scored so far. Predictions are recorded "
        'before the next session opens and scored afterwards. <a href="ledger.html">Full '
        "ledger</a>.</p>\n"
    )
    if not data.coverage:
        parts.append("<p>No ledger entries yet.</p>\n")
    else:
        rows = []
        for c in data.coverage:
            returns = _count_scored(data, c.signal, c.universe)
            rows.append(
                [
                    _e(c.signal),
                    _e(universe_name(c.universe)),
                    fmt_date(c.first),
                    fmt_date(c.last),
                    f"{c.recorded} / {c.sessions}",
                    str(len(c.missed)),
                    str(len(returns)),
                    fmt_pct(compounded_return(returns)),
                    fmt_pct(mean_return(returns)),
                ]
            )
        parts.append(
            _table(
                "Forward ledger per signal and universe (returns net of stored costs)",
                [
                    ("Signal", False),
                    ("Universe", False),
                    ("First as_of", False),
                    ("Last session", False),
                    ("Sessions recorded / expected", True),
                    ("Missed", True),
                    ("Scored holding periods", True),
                    ("Compounded net return", True),
                    ("Mean net return", True),
                ],
                rows,
                [4, 5, 6, 7, 8],
            )
        )
    parts.append("<h2>Verification</h2>\n")
    parts.append(_verification_line("Ledger", data.ledger_verification, data.ledger_present))
    parts.append(_verification_line("Outcomes", data.outcomes_verification, data.outcomes_present))
    return _page("Signal Audit Lab", "".join(parts), depth=0, info=info, data=data)


def _kv_table(caption: str, rows: Sequence[tuple[str, str]]) -> str:
    body = "\n".join(f'<tr><th scope="row">{_e(k)}</th><td>{v}</td></tr>' for k, v in rows)
    return (
        f'<div class="scroll"><table>\n<caption>{_e(caption)}</caption>\n'
        f"<tbody>\n{body}\n</tbody>\n</table></div>\n"
    )


def _perf_row(label: str, p: PerformanceSummary) -> list[str]:
    return [
        _e(label),
        fmt_pct(p.total_return),
        fmt_pct(p.cagr),
        fmt_pct(p.annual_volatility),
        fmt_num(p.sharpe),
        fmt_num(p.sortino),
        fmt_pct(p.max_drawdown),
        DASH if p.mean_daily_turnover is None else fmt_num(p.mean_daily_turnover),
    ]


def _report_page(item: ReportInput, data: SiteData, info: BuildInfo) -> str:
    r = item.report
    leak = r.leak
    t = r.thresholds
    parts = [
        f"<h1>Audit report: {_e(r.signal)}</h1>\n",
        f"<p>Verdict: {_badge(r.verdict)}</p>\n",
        "<ul>\n" + "\n".join(f"<li>{_e(x)}</li>" for x in r.reasons) + "\n</ul>\n",
        "<h2>Leak test (truncation)</h2>\n",
        _kv_table(
            "Leak test result",
            [
                ("Result", "passed" if leak.passed else "<strong>FAILED</strong>"),
                ("Cut dates tested", str(leak.cuts_tested)),
                ("Past scores that changed", str(leak.mismatched_cells)),
                (
                    "First mismatch",
                    DASH
                    if leak.first_mismatch_date is None
                    else f"{fmt_date(leak.first_mismatch_date)} / "
                    f"{_e(leak.first_mismatch_ticker or DASH)}",
                ),
            ],
        ),
        "<h2>Performance</h2>\n",
    ]
    if not leak.passed:
        parts.append('<p class="notice fail">VOID: computed from leaked scores.</p>\n')
    rows = [_perf_row(f"{fmt_bps(float(c))} bps", p) for c, p in _sorted_costs(r)]
    rows.append(_perf_row("Buy and hold", r.buy_and_hold))
    parts.append(
        _table(
            "Performance by cost level",
            [
                ("Cost", False),
                ("Total return", True),
                ("CAGR", True),
                ("Volatility", True),
                ("Sharpe", True),
                ("Sortino", True),
                ("Max drawdown", True),
                ("Mean daily turnover", True),
            ],
            rows,
            range(1, 8),
        )
    )
    parts += [
        "<h2>Statistics</h2>\n",
        _kv_table(
            "Statistical tests",
            [
                ("Permutation p-value", fmt_p(r.permutation_p_value)),
                ("Permutations", str(r.n_permutations)),
                ("Deflated Sharpe", fmt_num(r.deflated_sharpe)),
                ("Variants tried (n_trials)", str(r.n_trials)),
            ],
        ),
        "<h2>Thresholds used</h2>\n",
        _kv_table(
            "Verdict thresholds",
            [
                ("p_edge", f"{t.p_edge:g}"),
                ("p_no_edge", f"{t.p_no_edge:g}"),
                ("deflated_sharpe_edge", f"{t.deflated_sharpe_edge:g}"),
                ("base_cost_bps", f"{t.base_cost_bps:g}"),
                ("stress_cost_bps", f"{t.stress_cost_bps:g}"),
            ],
        ),
        "<h2>Data</h2>\n",
        _kv_table(
            "Data and setup",
            [
                ("Universe", _e(r.universe or DASH)),
                ("Data source", _e(r.data_source or DASH)),
                ("Period", f"{fmt_date(r.start)} to {fmt_date(r.end)}"),
                ("Sessions", str(r.n_sessions)),
                ("Top k (long-only)", str(r.top_k)),
            ],
        ),
        "<h3>Data checks</h3>\n",
        _list_or_none(r.data_checks),
    ]
    if r.model_cutoff is not None:
        c = r.model_cutoff
        parts += [
            "<h2>Model cutoff check</h2>\n",
            f"<p>Model cutoff check: {'passed' if c.passed else '<strong>failed</strong>'}</p>\n",
            _kv_table(
                "Model cutoff check",
                [
                    ("Model", _e(c.model_id)),
                    ("Training data cutoff", fmt_date(c.training_cutoff)),
                    ("Cutoff source", _e(c.cutoff_source or DASH)),
                    ("Audit period starts", fmt_date(c.audit_start)),
                ],
            ),
        ]
    parts += [
        "<h2>Checks not run</h2>\n",
        _list_or_none(r.checks_not_run),
        "<h2>Raw files</h2>\n<p>"
        f'<a href="../data/{_e(item.stem)}.json">{_e(item.stem)}.json</a>'
        + (
            f' · <a href="../data/{_e(item.stem)}.md">{_e(item.stem)}.md</a>'
            if item.has_markdown
            else ""
        )
        + "</p>\n",
    ]
    return _page(f"Audit report: {r.signal}", "".join(parts), depth=1, info=info, data=data)


def _list_or_none(items: Sequence[str]) -> str:
    if not items:
        return "<p>None.</p>\n"
    return "<ul>\n" + "\n".join(f"<li>{_e(x)}</li>" for x in items) + "\n</ul>\n"


def _ledger_page(data: SiteData, info: BuildInfo) -> str:
    parts = [
        "<h1>Forward ledger</h1>\n",
        _verification_line("Ledger", data.ledger_verification, data.ledger_present),
        _verification_line("Outcomes", data.outcomes_verification, data.outcomes_present),
        "<h2>How the hash chain works</h2>\n",
        "<p>Each ledger entry stores the SHA-256 hash of its own content and the hash of the "
        "entry before it, so editing or removing any past entry breaks every hash after it. "
        "Each outcome names the entry it scores by hash and has its own chain. An entry is "
        "refused if it is made after the next session opens. The git history of "
        "<code>records/</code> adds an independent timestamp.</p>\n",
        "<p>To re-verify: clone the repository and run "
        "<code>uv run sigaudit ledger verify</code>. The raw files are linked in the footer.</p>\n",
        "<h2>Coverage</h2>\n",
    ]
    if not data.coverage:
        parts.append("<p>No ledger entries yet.</p>\n")
    else:
        rows = [
            [
                _e(c.signal),
                _e(universe_name(c.universe)),
                fmt_date(c.first),
                fmt_date(c.last),
                f"{c.recorded} / {c.sessions}",
                _e(", ".join(d.isoformat() for d in c.missed) or "none"),
            ]
            for c in data.coverage
        ]
        parts.append(
            _table(
                "Sessions recorded per signal and universe",
                [
                    ("Signal", False),
                    ("Universe", False),
                    ("First as_of", False),
                    ("Last session", False),
                    ("Recorded / expected", True),
                    ("Missed dates", False),
                ],
                rows,
                [4],
            )
        )
    parts.append("<h2>Predictions</h2>\n")
    if not data.entries:
        parts.append("<p>No ledger entries yet.</p>\n")
    else:
        rows = []
        for e in sorted(data.entries, key=lambda e: e.seq):
            picks = ", ".join(f"{t} ({s:.4f})" for t, s in top_picks(e))
            rows.append(
                [
                    str(e.seq),
                    fmt_time(e.made_at),
                    _e(e.signal),
                    _e(e.universe or DASH),
                    fmt_date(e.as_of),
                    _e(picks),
                    f'<code title="{_e(e.hash)}">{_e(e.hash[:12])}</code>',
                ]
            )
        parts.append(
            _table(
                "Every ledger entry (top-k picks by score)",
                [
                    ("Seq", True),
                    ("Made at", False),
                    ("Signal", False),
                    ("Universe", False),
                    ("As of", False),
                    ("Picks (score)", False),
                    ("Hash", False),
                ],
                rows,
                [0],
            )
        )
    parts.append("<h2>Outcomes</h2>\n")
    if not data.outcomes:
        parts.append("<p>No scored outcomes yet.</p>\n")
    else:
        rows = []
        for o in sorted(data.outcomes, key=lambda o: o.seq):
            picks = ", ".join(f"{t} ({w * 100:.2f}%)" for t, w in sorted(o.weights.items()))
            rows.append(
                [
                    str(o.seq),
                    str(o.entry_seq),
                    _e(o.signal),
                    fmt_date(o.as_of),
                    fmt_date(o.entered),
                    fmt_date(o.exited),
                    _e(picks),
                    fmt_pct(o.gross_return),
                    fmt_bps(o.cost_bps),
                    fmt_pct(o.net_return),
                ]
            )
        parts.append(
            _table(
                "Every scored outcome",
                [
                    ("Seq", True),
                    ("Entry seq", True),
                    ("Signal", False),
                    ("As of", False),
                    ("Entered (open)", False),
                    ("Exited (open)", False),
                    ("Picks (weight)", False),
                    ("Gross return", True),
                    ("Cost (bps)", True),
                    ("Net return", True),
                ],
                rows,
                [0, 1, 7, 8, 9],
            )
        )
    return _page("Forward ledger", "".join(parts), depth=0, info=info, data=data)


def render_site(data: SiteData, info: BuildInfo) -> dict[str, str]:
    """Relative output path -> file content."""
    files = {
        "style.css": CSS,
        "index.html": _index(data, info),
        "ledger.html": _ledger_page(data, info),
        ".nojekyll": "",
    }
    for item in data.reports:
        files[f"reports/{item.stem}.html"] = _report_page(item, data, info)
    return dict(sorted(files.items()))
