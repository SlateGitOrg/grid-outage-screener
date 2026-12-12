from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from grid_outage_screener.acpf import solve_ac
from grid_outage_screener.dcpf import dc_flows, post_outage_flows, ptdf_lodf


def _injections(grid, scale):
    """Net P (pu) with every load at `scale` of base and the PV buses sharing the supply."""
    load = grid.base_load_mw * scale
    gen = grid.gen_share * load.sum()
    p = (gen - load) / grid.base_mva
    p[grid.slack_bus] = 0.0
    return p


def test_lodf_matches_dc_resolve_for_every_non_islanding_outage(grid, dataset):
    p, _ = dataset.ops.injections_pu(grid, 0)
    _, lodf, islanding = ptdf_lodf(grid)
    base = dc_flows(grid, p)
    checked = 0
    for k in range(grid.n_line):
        if islanding[k]:
            continue
        in_service = np.ones(grid.n_line, dtype=bool)
        in_service[k] = False
        resolved = dc_flows(grid, p, in_service)
        np.testing.assert_allclose(post_outage_flows(base, lodf, k), resolved, atol=1e-9)
        checked += 1
    assert checked == grid.n_line - 2


def test_islanding_outages_are_the_two_spurs_and_are_marked_exact_only(grid):
    _, lodf, islanding = ptdf_lodf(grid)
    assert np.flatnonzero(islanding).tolist() == sorted(grid.spur_lines.tolist())
    assert np.isnan(lodf[:, islanding]).all()
    in_service = np.ones(grid.n_line, dtype=bool)
    in_service[grid.spur_lines[0]] = False
    with pytest.raises(ValueError, match="islanded"):
        dc_flows(grid, np.zeros(grid.n_bus), in_service)


def test_ptdf_moves_a_unit_injection_to_the_slack(grid):
    ptdf, _, _ = ptdf_lodf(grid)
    assert np.allclose(ptdf[:, grid.slack_bus], 0.0)
    # injecting 1 pu at bus 5: flow out of bus 5 on its lines sums to 1
    bus = 5
    at_bus = np.where(grid.line_from == bus, 1.0, 0.0) - np.where(grid.line_to == bus, 1.0, 0.0)
    assert (ptdf[:, bus] * at_bus).sum() == pytest.approx(1.0, abs=1e-9)


def test_lodf_diagonal_and_outaged_line_flow(grid, dataset):
    _, lodf, islanding = ptdf_lodf(grid)
    assert np.allclose(np.diag(lodf)[~islanding], -1.0)
    p, _ = dataset.ops.injections_pu(grid, 0)
    flow = post_outage_flows(dc_flows(grid, p), lodf, 4)
    assert flow[4] == 0.0


def test_lossless_light_load_ac_active_flow_matches_dc_within_two_percent(grid):
    lossless = dataclasses.replace(
        grid, r=np.zeros(grid.n_line), b=np.zeros(grid.n_line), bus_shunt_b=np.zeros(grid.n_bus)
    )
    lossless.v_set = np.ones(grid.n_bus)
    p = _injections(grid, 0.25)
    q = np.zeros(grid.n_bus)
    res = solve_ac(lossless, p, q)
    assert res.converged
    ac_p = (res.sf_mva.real - res.st_mva.real) / 2.0
    dc = dc_flows(lossless, p)
    gap = np.abs(ac_p - dc) / grid.rating_mva
    assert gap.max() <= 0.02, gap.max()
    assert gap.max() > 0  # the AC and DC models are not identical


def test_dc_flows_detects_islanding_from_connectivity_not_from_the_matrix(grid):
    # cut every line of one bus: it is no longer connected to the slack
    bus = int(grid.line_to[grid.spur_lines[0]])
    in_service = ~((grid.line_from == bus) | (grid.line_to == bus))
    assert (~in_service).sum() >= 1
    with pytest.raises(ValueError, match="islanded"):
        dc_flows(grid, np.zeros(grid.n_bus), in_service)
