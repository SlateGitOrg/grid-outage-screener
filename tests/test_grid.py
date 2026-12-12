from __future__ import annotations

import numpy as np

from grid_outage_screener.acpf import solve_ac
from grid_outage_screener.grid import (
    PQ,
    PV,
    SLACK,
    WEAK_AREA,
    Grid,
    build_grid,
    sample_operating_points,
)


def test_topology_matches_the_specification(grid):
    assert grid.n_bus == 24
    assert grid.n_line == 36
    assert np.bincount(grid.bus_area).tolist() == [8, 8, 8]
    assert (grid.bus_type == SLACK).sum() == 1
    assert (grid.bus_type == PV).sum() == 5
    assert (grid.bus_type == PQ).sum() == 18
    assert 6 <= grid.diameter() <= 8
    ties = grid.line_area == -1
    assert ties.sum() == 5
    assert len(grid.spur_lines) == 2


def test_impedances_ratings_and_shunts_are_physical(grid):
    xr = grid.x / grid.r
    assert xr.min() >= 5.0 and xr.max() <= 10.0
    assert (grid.b > 0).all()
    assert (grid.rating_mva >= 40.0).all()
    assert grid.bus_shunt_b[grid.bus_area == WEAK_AREA].sum() > 0
    weak_lines = grid.line_area == WEAK_AREA
    other_lines = (grid.line_area >= 0) & ~weak_lines
    assert grid.x[weak_lines].min() > grid.x[other_lines].max() * 0.9  # long lines


def test_load_power_factors(grid):
    weak = grid.bus_area == WEAK_AREA
    assert np.allclose(grid.load_pf[weak], 0.85)
    assert grid.load_pf[~weak].min() >= 0.90 and grid.load_pf[~weak].max() <= 0.98


def test_building_twice_with_one_seed_is_identical():
    a, b = build_grid(7), build_grid(7)
    for name in ("r", "x", "b", "rating_mva", "v_set", "base_load_mw", "load_pf"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert not np.array_equal(a.x, build_grid(8).x)


def test_grid_round_trips_through_json_dict(grid):
    again = Grid.from_dict(grid.to_dict())
    assert again.to_dict() == grid.to_dict()
    assert again.bus_type.dtype.kind == "i"


def test_intact_grid_never_overloads_at_high_load(grid):
    ops = sample_operating_points(grid, 60, 99)
    for o in range(len(ops)):
        p, q = ops.injections_pu(grid, o)
        res = solve_ac(grid, p, q)
        assert res.converged
        assert np.nanmax(res.loading) <= 1.0, (o, np.nanmax(res.loading))


def test_operating_points_span_the_load_range_with_a_daily_shape(grid):
    ops = sample_operating_points(grid, 400, 5)
    assert 0.69 <= ops.scale.min() < 0.75
    assert 1.10 < ops.scale.max() <= 1.16
    again = sample_operating_points(grid, 400, 5)
    assert np.array_equal(ops.p_load_mw, again.p_load_mw)
    # supply tracks demand: the PV buses carry their configured shares of the total load
    share = ops.p_gen_mw[:, grid.gen_share > 0].sum(axis=1) / ops.p_load_mw.sum(axis=1)
    assert np.allclose(share, grid.gen_share.sum())


def test_injections_leave_the_slack_and_pv_reactive_free(grid):
    ops = sample_operating_points(grid, 3, 1)
    p, q = ops.injections_pu(grid, 0)
    assert p[grid.slack_bus] == 0.0
    assert (q[grid.bus_type != PQ] == 0.0).all()
    assert (q[grid.bus_type == PQ] < 0).all()
