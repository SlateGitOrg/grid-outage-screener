from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from grid_outage_screener.dataset import (
    ISLANDED,
    NONCONVERGED,
    OK,
    TRAIN,
    build_dataset,
    grid_fingerprint,
    load_dataset,
    outage_severity,
    save_dataset,
    split_lines,
)
from grid_outage_screener.dcpf import ptdf_lodf
from grid_outage_screener.grid import WEAK_AREA


def test_split_sizes(dataset):
    assert (dataset.op_split == 0).sum() == 80
    assert (dataset.op_split == 1).sum() == 20
    assert (dataset.op_split == 2).sum() == 30
    assert len(dataset) == len(dataset.op_idx) == len(dataset.loading)


def test_about_seventy_percent_of_outage_lines_train_and_the_rest_are_held_out(grid, dataset):
    n_candidates = grid.n_line - 2
    assert len(dataset.train_lines) == 24 and len(dataset.heldout_lines) == 10
    assert abs(len(dataset.train_lines) / n_candidates - 0.7) < 0.02
    assert not set(dataset.train_lines) & set(dataset.heldout_lines)


def test_evaluation_outages_are_never_seen_in_training(grid, dataset):
    seen = set(dataset.outage[dataset.split == TRAIN].tolist())
    assert seen == set(dataset.train_lines.tolist())
    for name in ("val", "test"):
        outages = set(dataset.outage[dataset.select(name)].tolist())
        assert outages == set(dataset.heldout_lines.tolist()) | set(grid.spur_lines.tolist())
        assert not outages & seen


def test_severity_ranking_spreads_severe_outages_over_both_sides(grid):
    sev = outage_severity(grid)
    train, held = split_lines(grid, 0)
    top = np.argsort(-sev)[:6]
    assert len(set(top) & set(train)) >= 2 and len(set(top) & set(held)) >= 1


def test_islanding_outages_are_marked_exact_only(grid, dataset):
    _, _, islanding = ptdf_lodf(grid)
    isl = islanding[dataset.outage]
    assert ((dataset.status == ISLANDED) == isl).all()
    assert np.isnan(dataset.dc_loading[isl]).all()
    assert not dataset.overloaded()[isl].any()


def test_ac_truth_converges_almost_everywhere(dataset):
    n_islanded = (dataset.status == ISLANDED).sum()
    assert n_islanded == 2 * 50  # both spurs, in each of the 50 validation and test points
    assert (dataset.status == NONCONVERGED).sum() < 0.03 * len(dataset)
    assert (dataset.status == OK).sum() + n_islanded + (
        dataset.status == NONCONVERGED
    ).sum() == len(dataset)
    assert np.isnan(dataset.loading[dataset.status == NONCONVERGED]).all()


def test_the_outaged_line_has_no_loading(dataset):
    rows = np.flatnonzero(dataset.status == OK)[:200]
    assert np.isnan(dataset.loading[rows, dataset.outage[rows]]).all()
    others = np.delete(dataset.loading[rows[0]], dataset.outage[rows[0]])
    assert not np.isnan(others).any()


def test_test_cycle_has_five_to_ten_percent_overloaded_contingencies(dataset):
    test = dataset.select("test")
    share = dataset.overloaded()[test].mean()
    assert 0.05 <= share <= 0.10, share


def test_weak_area_loading_exceeds_active_loading_by_ten_percent(grid, dataset):
    over = dataset.overloaded()
    rows = np.flatnonzero(over)
    weak_lines = np.flatnonzero(grid.line_area == WEAK_AREA)
    gaps = []
    for s in rows:
        worst = int(np.nanargmax(dataset.loading[s]))
        if worst in weak_lines:
            gaps.append(dataset.loading[s, worst] / dataset.p_loading[s, worst] - 1.0)
    assert len(gaps) >= 10
    assert np.median(gaps) >= 0.10, np.median(gaps)


def test_same_seed_gives_an_identical_dataset(grid):
    a = build_dataset(grid, n_train=4, n_val=2, n_test=2)
    b = build_dataset(grid, n_train=4, n_val=2, n_test=2)
    assert np.array_equal(a.loading, b.loading, equal_nan=True)
    assert np.array_equal(a.dc_loading, b.dc_loading, equal_nan=True)
    assert np.array_equal(a.outage, b.outage)
    c = build_dataset(grid, seed=1, n_train=4, n_val=2, n_test=2)
    assert not np.array_equal(a.ops.p_load_mw, c.ops.p_load_mw)


def test_save_and_load_round_trip(grid, tmp_path):
    ds = build_dataset(grid, n_train=3, n_val=2, n_test=2)
    path = str(tmp_path / "scenarios.npz")
    save_dataset(ds, path)
    back = load_dataset(grid, path)
    assert np.array_equal(back.loading, ds.loading, equal_nan=True)
    assert np.array_equal(back.node_x, ds.node_x)
    assert back.select("test").tolist() == ds.select("test").tolist()


def test_load_rejects_scenarios_built_on_a_different_grid(grid, tmp_path):
    ds = build_dataset(grid, n_train=3, n_val=2, n_test=2)
    path = str(tmp_path / "scenarios.npz")
    save_dataset(ds, path)
    other = dataclasses.replace(grid, x=grid.x * 1.01)
    assert grid_fingerprint(other) != grid_fingerprint(grid)
    with pytest.raises(ValueError, match="different grid"):
        load_dataset(other, path)
