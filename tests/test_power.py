from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from signal_audit.audit.backtest import open_to_open_returns, rank_ic
from signal_audit.audit.leakage import truncation_test
from signal_audit.audit.power import (
    PowerConfig,
    PowerRun,
    PowerStudy,
    PowerTask,
    minimum_detectable,
    run_power_study,
    run_seeds,
    summarize_cell,
    top_k_for,
    wilson_interval,
)
from signal_audit.audit.report import Verdict
from signal_audit.cli import app
from signal_audit.data.synthetic import FactorMarketParams, factor_market
from signal_audit.integrity import check_power_studies, run_integrity
from signal_audit.signals.base import align_scores
from signal_audit.signals.examples import OpenToCloseSignal

runner = CliRunner()


def _tiny_config(**update: object) -> PowerConfig:
    base = PowerConfig(
        seed=3,
        runs=3,
        n_permutations=20,
        n_sessions=300,
        universe_sizes=[6, 9],
        planted_ics=[0.0, 0.3],
    )
    return base.model_copy(update=update)


@pytest.fixture(scope="module")
def tiny_study() -> PowerStudy:
    return run_power_study(_tiny_config())


# --- synthetic factor market ------------------------------------------------


def test_factor_market_is_seeded_and_shares_noise_across_strengths() -> None:
    a = factor_market(200, 5, planted_ic=0.1, seed=4)
    b = factor_market(200, 5, planted_ic=0.1, seed=4)
    zero = factor_market(200, 5, planted_ic=0.0, seed=4)
    other = factor_market(200, 5, planted_ic=0.1, seed=5)
    pd.testing.assert_frame_equal(a.opens, b.opens)
    pd.testing.assert_frame_equal(a.closes / a.opens, zero.closes / zero.opens)
    assert not np.allclose(a.opens.to_numpy(), zero.opens.to_numpy())
    assert not np.allclose(a.opens.to_numpy(), other.opens.to_numpy())


def test_factor_market_rejects_bad_strength() -> None:
    with pytest.raises(ValueError, match="planted_ic"):
        factor_market(100, 5, planted_ic=1.0, seed=0)


def test_factor_market_volatility_and_correlation_are_in_range() -> None:
    data = factor_market(4000, 20, planted_ic=0.0, seed=1)
    returns = open_to_open_returns(data).iloc[:-1]
    vol = returns.std()
    assert ((vol > 0.011) & (vol < 0.015)).all()
    corr = returns.corr().to_numpy()
    off_diagonal = corr[~np.eye(len(corr), dtype=bool)]
    assert 0.5 < off_diagonal.mean() < 0.7


def test_open_to_close_signal_passes_the_truncation_test() -> None:
    data = factor_market(400, 9, planted_ic=0.2, seed=2)
    report = truncation_test(OpenToCloseSignal(), data)
    assert report.passed
    assert report.mismatched_cells == 0


def test_realised_ic_tracks_planted_ic() -> None:
    signal = OpenToCloseSignal()
    strong = factor_market(2000, 30, planted_ic=0.1, seed=8)
    flat = factor_market(2000, 30, planted_ic=0.0, seed=8)
    strong_ic = rank_ic(align_scores(signal.compute(strong), strong), strong).mean()
    flat_ic = rank_ic(align_scores(signal.compute(flat), flat), flat).mean()
    assert 0.07 < strong_ic < 0.12
    assert abs(flat_ic) < 0.02


# --- rank IC ------------------------------------------------------------------


def test_rank_ic_pairs_score_at_t_with_the_return_from_t_plus_1() -> None:
    data = factor_market(60, 6, planted_ic=0.0, seed=9)
    earned = open_to_open_returns(data).shift(-1)
    ic = rank_ic(earned, data)
    assert len(ic) == len(data.dates) - 2
    np.testing.assert_allclose(ic.to_numpy(), 1.0)
    np.testing.assert_allclose(rank_ic(-earned, data).to_numpy(), -1.0)
    # The same-day return is not what a position decided at T earns.
    same_day = rank_ic(open_to_open_returns(data), data)
    assert abs(same_day.mean()) < 0.5


def test_rank_ic_skips_dates_with_fewer_than_two_scored_tickers() -> None:
    data = factor_market(30, 4, planted_ic=0.0, seed=9)
    scores = open_to_open_returns(data).shift(-1)
    scores.iloc[5, 1:] = np.nan
    ic = rank_ic(scores, data)
    assert data.dates[5] not in ic.index
    assert data.dates[6] in ic.index


# --- helpers --------------------------------------------------------------------


def test_top_k_is_a_third_of_the_universe() -> None:
    assert [top_k_for(n) for n in (2, 9, 30, 100)] == [1, 3, 10, 33]


def test_wilson_interval_known_values() -> None:
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)
    assert wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_run_seeds_ignore_strength_but_differ_by_run_and_size() -> None:
    assert run_seeds(0, 9, 1) == run_seeds(0, 9, 1)
    assert run_seeds(0, 9, 1) != run_seeds(0, 9, 2)
    assert run_seeds(0, 9, 1) != run_seeds(0, 30, 1)
    assert run_seeds(0, 9, 1) != run_seeds(1, 9, 1)


def _run(verdict: Verdict, p: float = 0.01, run: int = 0) -> PowerRun:
    return PowerRun(
        run=run,
        market_seed=1,
        permutation_seed=2,
        verdict=verdict,
        leak_passed=True,
        realised_ic=0.01,
        permutation_p_value=p,
        deflated_sharpe=0.99,
        sharpe_by_cost_bps={"0": 1.0, "10": 0.8, "25": 0.5},
        mean_daily_turnover=0.3,
        buy_and_hold_sharpe=0.4,
    )


def test_minimum_detectable_is_smallest_ic_at_target() -> None:
    keys = ["0", "10", "25"]
    hit, miss = Verdict.EDGE_SURVIVES, Verdict.NO_EDGE
    cells = [
        summarize_cell(9, 0.01, [_run(miss), _run(miss)], keys, 0.05),
        summarize_cell(9, 0.02, [_run(hit), _run(hit)], keys, 0.05),
        summarize_cell(9, 0.03, [_run(hit), _run(hit)], keys, 0.05),
        summarize_cell(30, 0.02, [_run(hit), _run(miss)], keys, 0.05),
    ]
    assert minimum_detectable(cells, 0.8) == {"9": 0.02, "30": None}


@pytest.mark.parametrize("grid", [{"universe_sizes": [9, 30, 9]}, {"planted_ics": [0.0, 0.1, 0.1]}])
def test_config_rejects_duplicate_grid_values(grid: dict[str, list[float]]) -> None:
    with pytest.raises(ValidationError, match="must be unique"):
        PowerConfig.model_validate(grid)


# --- the study --------------------------------------------------------------------


def test_big_edge_is_detected_and_zero_edge_rarely_is() -> None:
    config = PowerConfig(
        seed=0,
        runs=8,
        n_permutations=50,
        n_sessions=750,
        universe_sizes=[9],
        planted_ics=[0.0, 0.3],
    )
    study = run_power_study(config)
    zero, big = study.cell(9, 0.0), study.cell(9, 0.3)
    assert zero is not None and big is not None
    assert big.count(Verdict.EDGE_SURVIVES) >= 7
    assert zero.count(Verdict.EDGE_SURVIVES) <= 1
    assert zero.count(Verdict.LEAK_DETECTED) == big.count(Verdict.LEAK_DETECTED) == 0
    assert big.mean_realised_ic > 0.2
    assert study.minimum_detectable_ic == {"9": 0.3}


def test_study_is_deterministic_and_order_independent(tiny_study: PowerStudy) -> None:
    def backwards(
        fn: Callable[[PowerTask], PowerRun], tasks: Iterable[PowerTask]
    ) -> Iterator[PowerRun]:
        items = list(tasks)
        results = [fn(t) for t in reversed(items)]
        return iter(list(reversed(results)))

    again = run_power_study(_tiny_config(), map_fn=backwards)
    assert again == tiny_study
    assert again.model_dump_json() == tiny_study.model_dump_json()
    other = run_power_study(_tiny_config(seed=4))
    assert other != tiny_study


def test_study_cells_cover_the_grid(tiny_study: PowerStudy) -> None:
    assert [(c.n_tickers, c.planted_ic) for c in tiny_study.cells] == [
        (6, 0.0),
        (6, 0.3),
        (9, 0.0),
        (9, 0.3),
    ]
    for c in tiny_study.cells:
        assert sum(c.verdict_counts.values()) == c.n_runs == 3
        assert c.top_k == top_k_for(c.n_tickers)
        assert c.detection_ci_low <= c.detection_rate <= c.detection_ci_high
    assert tiny_study.recomputed() == tiny_study
    assert tiny_study.run_verdict_problems() == []


def test_markdown_renders_from_json(tiny_study: PowerStudy) -> None:
    loaded = PowerStudy.model_validate_json(tiny_study.model_dump_json(indent=2))
    text = loaded.to_markdown()
    assert text == tiny_study.to_markdown()
    assert "## Minimum detectable edge" in text
    assert "## How to read this against the real NO_EDGE verdicts" in text
    assert "| 9 | 3 | 0.3000 |" in text


def test_markdown_prose_follows_the_numbers(tiny_study: PowerStudy) -> None:
    reached = tiny_study.model_copy(update={"minimum_detectable_ic": {"6": 0.3, "9": 0.3}})
    missed = tiny_study.model_copy(update={"minimum_detectable_ic": {"6": None, "9": None}})
    assert "planted IC 0.3000 was the smallest grid edge" in reached.to_markdown()
    assert "9 tickers: not reached in grid" in missed.to_markdown()
    assert "does not rule out an edge of any size" in missed.to_markdown()
    no_ref = tiny_study.model_copy(
        update={"config": tiny_study.config.model_copy(update={"reference_n_tickers": 50})}
    )
    assert "was not in this grid" in no_ref.to_markdown()


def test_only_a_changed_market_adds_the_variant_section(tiny_study: PowerStudy) -> None:
    assert "How this variant differs" not in tiny_study.to_markdown()
    slow = run_power_study(_tiny_config(market=FactorMarketParams(persistence=0.99)))
    text = slow.to_markdown()
    assert "- `persistence`: 0.99 (default 0.95)" in text

    def turnover(study: PowerStudy) -> float:
        cell = study.cell(9, 0.0)
        assert cell is not None
        return float(np.mean([r.mean_daily_turnover for r in cell.runs]))

    assert turnover(slow) < 0.7 * turnover(tiny_study)
    assert f"- 9 tickers: {turnover(slow):.4f}" in text


# --- integrity ---------------------------------------------------------------------


def _write(directory: Path, study: PowerStudy, stem: str = "power_study") -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path, md_path = directory / f"{stem}.json", directory / f"{stem}.md"
    json_path.write_text(study.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(study.to_markdown(), encoding="utf-8")
    return json_path, md_path


def test_integrity_passes_a_fresh_study(tmp_path: Path, tiny_study: PowerStudy) -> None:
    _write(tmp_path, tiny_study)
    result = check_power_studies(tmp_path)
    assert result.passed, result.problems


def test_integrity_catches_an_edited_markdown(tmp_path: Path, tiny_study: PowerStudy) -> None:
    _, md = _write(tmp_path, tiny_study)
    md.write_text(md.read_text(encoding="utf-8").replace("| 9 | 3 |", "| 9 | 4 |"), "utf-8")
    result = check_power_studies(tmp_path)
    assert not result.passed
    assert any("power_study.md" in p for p in result.problems)


def test_integrity_catches_an_edited_detection_rate(tmp_path: Path, tiny_study: PowerStudy) -> None:
    json_path, _ = _write(tmp_path, tiny_study)
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    raw["cells"][0]["detection_rate"] = 0.9
    edited = PowerStudy.model_validate(raw)
    _write(tmp_path, edited)  # markdown re-rendered too, so only the recompute can catch it
    result = check_power_studies(tmp_path)
    assert not result.passed
    assert any("per-run results" in p for p in result.problems)


def test_integrity_catches_an_edited_run_verdict(tmp_path: Path, tiny_study: PowerStudy) -> None:
    raw = json.loads(tiny_study.model_dump_json())
    first = raw["cells"][0]["runs"][0]
    first["verdict"] = "EDGE_SURVIVES" if first["verdict"] != "EDGE_SURVIVES" else "NO_EDGE"
    edited = PowerStudy.model_validate(raw).recomputed()  # summaries made consistent
    _write(tmp_path, edited)
    result = check_power_studies(tmp_path)
    assert not result.passed
    assert any("stored verdict" in p for p in result.problems)


def test_integrity_flags_unpaired_and_invalid_files(tmp_path: Path) -> None:
    (tmp_path / "lonely.json").write_text("{}", encoding="utf-8")
    (tmp_path / "lonely.md").write_text("x", encoding="utf-8")
    (tmp_path / "orphan.md").write_text("x", encoding="utf-8")
    result = check_power_studies(tmp_path)
    assert any("not a valid power study" in p for p in result.problems)
    assert any("orphan.md has no matching .json" in p for p in result.problems)


def test_run_integrity_includes_power_studies(tmp_path: Path, tiny_study: PowerStudy) -> None:
    _, md = _write(tmp_path / "reports" / "power", tiny_study)
    md.write_text("edited\n", encoding="utf-8")
    results = {r.name: r for r in run_integrity(tmp_path, git=lambda args: (0, "false"))}
    assert not results["power studies"].passed


# --- CLI -------------------------------------------------------------------------------


def test_cli_power_study_writes_json_and_markdown(tmp_path: Path) -> None:
    out = tmp_path / "power"
    result = runner.invoke(
        app,
        [
            "power-study",
            "--runs", "2",
            "--permutations", "10",
            "--sessions", "200",
            "--sizes", "6",
            "--ics", "0,0.3",
            "--workers", "1",
            "--out", str(out),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    study = PowerStudy.model_validate_json((out / "power_study.json").read_text("utf-8"))
    assert (out / "power_study.md").read_text("utf-8") == study.to_markdown()
    assert study.config.universe_sizes == [6]
    assert study.config.planted_ics == [0.0, 0.3]
    assert check_power_studies(out).passed


def test_cli_power_study_rejects_bad_grid(tmp_path: Path) -> None:
    result = runner.invoke(app, ["power-study", "--ics", "a,b", "--out", str(tmp_path)])
    assert result.exit_code != 0


def test_cli_power_study_rejects_duplicate_grid_values(tmp_path: Path) -> None:
    result = runner.invoke(app, ["power-study", "--sizes", "9,9", "--out", str(tmp_path)])
    assert result.exit_code == 2
    assert not list(tmp_path.iterdir())


def test_cli_power_study_variant_has_its_own_files(tmp_path: Path) -> None:
    small = ["--runs", "1", "--permutations", "10", "--sessions", "200", "--sizes", "6"]
    args = ["power-study", *small, "--ics", "0", "--workers", "1", "--out", str(tmp_path)]
    result = runner.invoke(app, [*args, "--persistence", "0.99", "--name", "slow"])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == ["slow.json", "slow.md"]
    study = PowerStudy.model_validate_json((tmp_path / "slow.json").read_text("utf-8"))
    assert study.config.market.persistence == 0.99
    assert check_power_studies(tmp_path).passed


@pytest.mark.parametrize("bad", [["--persistence", "1"], ["--name", "../x"]])
def test_cli_power_study_rejects_bad_variant_options(tmp_path: Path, bad: list[str]) -> None:
    result = runner.invoke(app, ["power-study", *bad, "--out", str(tmp_path / "out")])
    assert result.exit_code == 2
    assert not (tmp_path / "out").exists()
