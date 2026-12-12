from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from grid_outage_screener import screen
from grid_outage_screener.dataset import ISLANDED, NONCONVERGED, OK
from grid_outage_screener.grid import WEAK_AREA
from grid_outage_screener.report import (
    DC_MARGIN,
    GNN_MARGIN,
    calibrated_threshold,
    compare_screens,
)
from grid_outage_screener.screen import (
    calibrate_threshold,
    dc_scores,
    gnn_scores,
    run_cycle,
)


@pytest.fixture(scope="module")
def comparison(dataset, model):
    return compare_screens(dataset, model)


def test_threshold_is_just_under_the_lowest_overloaded_score():
    scores = np.array([0.2, 0.95, 1.1, 0.5, 1.3])
    overloaded = np.array([False, True, True, False, True])
    assert calibrate_threshold(scores, overloaded, 0.0) == 0.95
    assert calibrate_threshold(scores, overloaded, 0.08) == pytest.approx(0.87)
    with pytest.raises(ValueError, match="at least one"):
        calibrate_threshold(scores, np.zeros(5, dtype=bool), 0.0)


def test_threshold_comes_from_validation_scores_only(dataset, model):
    val = dataset.select("val")
    expected = gnn_scores(model, dataset, val)[dataset.overloaded()[val]].min() - GNN_MARGIN
    got = calibrated_threshold(dataset, lambda ids: gnn_scores(model, dataset, ids), GNN_MARGIN)
    assert got == pytest.approx(expected)


def test_gnn_screen_misses_no_test_overload_and_avoids_most_ac_solves(comparison):
    gnn = comparison.reports[2]
    assert gnn.overloaded >= 15
    assert gnn.missed == 0 and gnn.recall == 1.0
    assert gnn.avoided_share >= 0.60


def test_dc_screen_at_one_misses_overloads_in_the_low_power_factor_area(dataset, comparison):
    dc = comparison.reports[0]
    assert dc.missed >= 1
    assert any(m.line_area == WEAK_AREA for m in dc.missed_overloads)
    for m in dc.missed_overloads:
        assert m.ac_loading > 1.0 and m.dc_loading < 1.0
    weak = [m for m in dc.missed_overloads if m.line_area == WEAK_AREA]
    gaps = [m.ac_loading / m.ac_p_loading - 1.0 for m in weak]
    assert np.median(gaps) >= 0.10 and max(gaps) >= 0.25  # reactive flow the DC model cannot see


def test_a_dc_margin_is_not_enough_for_the_weak_area(comparison):
    margin_dc = comparison.reports[1]
    assert margin_dc.threshold == pytest.approx(1.0 - DC_MARGIN)
    assert margin_dc.missed >= 1  # outage 20 loads line 28 in the weak area 30% above its P loading
    assert margin_dc.caught > comparison.reports[0].caught


def test_counts_reconcile_and_recall_one_means_every_overload_is_flagged(dataset, comparison):
    test = dataset.select("test")
    for r in comparison.reports:
        assert r.counts_reconcile()
        assert r.flagged + r.skipped == r.total == len(test)
        assert r.caught + r.missed == r.overloaded
        assert r.flagged_mask.sum() == r.flagged
        if r.recall == 1.0:
            assert dataset.overloaded()[test][~r.flagged_mask].sum() == 0
        assert len(r.missed_overloads) == r.missed


def test_islanding_contingencies_are_always_flagged(dataset, comparison):
    test = dataset.select("test")
    islanded = dataset.status[test] == ISLANDED
    for r in comparison.reports:
        assert r.flagged_mask[islanded].all()
        assert r.exact_only == islanded.sum()
    assert comparison.reports[0].exact_only == 2 * 30


def test_a_flagged_solve_that_does_not_converge_is_an_alarm(dataset, monkeypatch):
    """Convergence is read from the exact solve's own result, never from the dataset."""
    test = dataset.select("test")
    victim = int(test[np.flatnonzero(dataset.status[test] == OK)[0]])
    real = screen.exact_solve

    def fake(ds, scenario):
        res = real(ds, scenario)
        return dataclasses.replace(res, converged=False) if scenario == victim else res

    monkeypatch.setattr(screen, "exact_solve", fake)
    high = lambda ids: np.where(ids == victim, 10.0, 0.0)  # noqa: E731 - flags only the victim
    report = run_cycle(dataset, test, "one flagged", high, 1.0)
    assert report.alarms == 1
    assert report.flagged == report.exact_only + 1
    assert report.skipped_nonconverged == 0


def test_a_skipped_non_converged_case_is_not_flagged_but_is_reported(dataset):
    """A real screen cannot see non-convergence before solving, so it is not flagged for it."""
    ds = copy.copy(dataset)
    ds.status = dataset.status.copy()
    test = ds.select("test")
    victim = int(test[np.flatnonzero(dataset.status[test] == OK)[0]])
    ds.status[victim] = NONCONVERGED
    low = lambda ids: np.zeros(len(ids))  # noqa: E731 - a screen that calls everything safe
    report = run_cycle(ds, test, "all safe", low, 10.0)
    assert not report.flagged_mask[list(test).index(victim)]
    assert report.alarms == 0
    assert report.skipped_nonconverged == 1
    assert report.flagged == report.exact_only


def test_a_nan_score_is_flagged_not_skipped(dataset):
    test = dataset.select("test")[:20]
    report = run_cycle(dataset, test, "nan", lambda ids: np.full(len(ids), np.nan), 10.0)
    assert report.flagged == len(test)


def test_cycle_time_uses_the_injected_clock(dataset):
    ticks = iter([10.0, 10.75])
    report = run_cycle(
        dataset,
        dataset.select("test")[:6],
        "clocked",
        lambda ids: np.zeros(len(ids)),
        0.5,
        clock=lambda: next(ticks),
    )
    assert report.seconds == pytest.approx(0.75)


def test_lowering_the_threshold_flags_more_and_never_catches_fewer(dataset, model):
    test = dataset.select("test")
    scorer = lambda ids: gnn_scores(model, dataset, ids)  # noqa: E731
    reports = [run_cycle(dataset, test, "t", scorer, t) for t in (1.1, 1.0, 0.9, 0.7)]
    assert [r.flagged for r in reports] == sorted(r.flagged for r in reports)
    assert [r.caught for r in reports] == sorted(r.caught for r in reports)


def test_dc_scores_are_the_worst_lodf_loading(dataset):
    ids = dataset.select("test")[:15]
    scores = dc_scores(dataset, ids)
    for s, score in zip(ids, scores, strict=True):
        if dataset.status[s] == ISLANDED:
            assert np.isnan(score)
        else:
            assert score == pytest.approx(np.nanmax(dataset.dc_loading[s]))


def test_exact_cycle_time_is_reported(comparison):
    assert comparison.exact_seconds > 0
    assert comparison.n_test == 360
