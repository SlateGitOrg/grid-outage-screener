from __future__ import annotations

import numpy as np
import pytest

from _grids import three_bus
from grid_outage_screener.acpf import _jacobian, build_ybus, connected_components, solve_ac


def test_ybus_matches_hand_computed_matrix():
    # y01 = 1/(0.02+j0.06) = 5-j15, y12 = 1/(0.03+j0.09) = 10/3-j10, y02 = 1/(0.025+j0.075) = 4-j12
    expected = np.array(
        [
            [9 - 27j, -(5 - 15j), -(4 - 12j)],
            [-(5 - 15j), 5 + 10 / 3 - 25j, -(10 / 3 - 10j)],
            [-(4 - 12j), -(10 / 3 - 10j), 4 + 10 / 3 - 22j],
        ]
    )
    np.testing.assert_allclose(build_ybus(three_bus()), expected, atol=1e-12)


def test_ybus_includes_line_charging_and_bus_shunts():
    y = build_ybus(three_bus(b=0.04, shunt=0.1))
    # two lines meet at every bus: each adds j b/2 = j0.02 to the diagonal, plus the j0.1 shunt
    expected_diag = np.diag(build_ybus(three_bus())) + 2 * 0.02j + 0.1j
    np.testing.assert_allclose(np.diag(y), expected_diag, atol=1e-12)
    assert y[0, 1] == build_ybus(three_bus())[0, 1]


def test_ybus_drops_out_of_service_lines():
    y = build_ybus(three_bus(), np.array([True, True, False]))
    assert y[0, 2] == 0 and y[2, 0] == 0
    assert y[0, 0] == pytest.approx(5 - 15j)


def test_three_bus_converges_with_zero_mismatch_and_slack_balance():
    grid = three_bus(b=0.02)
    # bus 1 generates 0.6 pu, bus 2 draws 0.9 pu + 0.3 pu reactive
    p = np.array([0.0, 0.6, -0.9])
    q = np.array([0.0, 0.0, -0.3])
    res = solve_ac(grid, p, q)
    assert res.converged and res.iterations <= 6
    v = res.v
    s = v * np.conj(build_ybus(grid) @ v)
    assert abs(s[1].real - 0.6) < 1e-8
    assert abs(s[2] - (-0.9 - 0.3j)) < 1e-8
    losses_pu = res.losses_mw / grid.base_mva
    assert losses_pu > 0
    # slack P = active load - other generation + losses, to 1e-8 pu
    assert res.slack_p_mw / grid.base_mva == pytest.approx(0.9 - 0.6 + losses_pu, abs=1e-8)
    assert abs(v[1]) == pytest.approx(1.01) and abs(v[0]) == pytest.approx(1.02)


def test_branch_flows_are_consistent_with_bus_injections():
    grid = three_bus(b=0.02)
    res = solve_ac(grid, np.array([0.0, 0.6, -0.9]), np.array([0.0, 0.0, -0.3]))
    # power leaving bus 2 into its two lines (line charging included) equals its injection
    out_of_2 = (res.st_mva[1] + res.st_mva[2]) / grid.base_mva
    assert out_of_2 == pytest.approx(-0.9 - 0.3j, abs=1e-8)
    # a lossy line absorbs power: |Sf| and |St| differ and the sum is the loss
    assert (res.sf_mva[0] + res.st_mva[0]).real > 0


def test_losses_are_zero_without_resistance():
    grid = three_bus(r_scale=0.0)
    res = solve_ac(grid, np.array([0.0, 0.6, -0.9]), np.array([0.0, 0.0, -0.3]))
    assert res.converged
    assert abs(res.losses_mw) < 1e-6


def test_analytic_jacobian_matches_finite_differences():
    grid = three_bus(b=0.02)
    ybus = build_ybus(grid)
    vm = np.array([1.02, 1.01, 0.97])
    va = np.array([0.0, -0.03, -0.08])
    v = vm * np.exp(1j * va)
    ds_dva, ds_dvm = _jacobian(ybus, v)

    def injection(vm_, va_):
        vv = vm_ * np.exp(1j * va_)
        return vv * np.conj(ybus @ vv)

    h = 1e-6
    for j in range(3):
        d = np.zeros(3)
        d[j] = h
        num_va = (injection(vm, va + d) - injection(vm, va - d)) / (2 * h)
        num_vm = (injection(vm + d, va) - injection(vm - d, va)) / (2 * h)
        np.testing.assert_allclose(ds_dva[:, j], num_va, atol=1e-6)
        np.testing.assert_allclose(ds_dvm[:, j], num_vm, atol=1e-6)


def test_connected_components_labels_each_island():
    labels = connected_components(5, np.array([0, 3]), np.array([1, 4]))
    assert labels[0] == labels[1] and labels[3] == labels[4]
    assert len({labels[0], labels[2], labels[3]}) == 3


def test_islanding_outage_is_detected_and_the_rest_solves():
    grid = three_bus()
    # bus 2 hangs off bus 0 only once line 1-2 is out; losing both lines to bus 2 islands it
    in_service = np.array([True, False, False])
    res = solve_ac(grid, np.array([0.0, 0.6, -0.9]), np.array([0.0, 0.0, -0.3]), in_service)
    assert res.islanded
    assert res.energized.tolist() == [True, True, False]
    assert np.isnan(res.v[2])
    assert res.converged  # the energised part still solves; its loads that were lost are gone


def test_non_convergence_is_reported_never_as_safe():
    grid = three_bus()
    res = solve_ac(grid, np.array([0.0, 0.6, -40.0]), np.array([0.0, 0.0, -40.0]))
    assert not res.converged
    assert np.isnan(res.loading).all()
    assert np.isnan(res.s_max_mva).all()


def test_iteration_cap_is_honoured():
    res = solve_ac(three_bus(), np.array([0.0, 0.6, -0.9]), np.array([0.0, 0.0, -0.3]), max_iter=1)
    assert not res.converged and res.iterations == 1


def test_full_grid_satisfies_power_balance(grid, dataset):
    for op in (0, 50, 120):
        p, q = dataset.ops.injections_pu(grid, op)
        for outage in (-1, 3, 20):
            in_service = np.ones(grid.n_line, dtype=bool)
            if outage >= 0:
                in_service[outage] = False
            res = solve_ac(grid, p, q, in_service)
            assert res.converged and res.max_mismatch < 1e-8
            assert res.slack_p_mw / grid.base_mva == pytest.approx(
                -p.sum() + res.losses_mw / grid.base_mva, abs=1e-7
            )
            v = res.v
            s = v * np.conj(build_ybus(grid, in_service) @ v)
            pq = grid.bus_type == 2
            np.testing.assert_allclose(s[pq], p[pq] + 1j * q[pq], atol=1e-8)


def test_a_converged_solution_on_the_collapsed_low_voltage_branch_is_an_alarm(monkeypatch):
    grid = three_bus(b=0.02)
    p, q = np.array([0.0, 0.6, -0.9]), np.array([0.0, 0.0, -0.3])
    assert solve_ac(grid, p, q).converged
    # the same solution counts as collapsed once the floor sits above its lowest voltage
    monkeypatch.setattr("grid_outage_screener.acpf.V_COLLAPSE", 1.5)
    res = solve_ac(grid, p, q)
    assert not res.converged and res.max_mismatch < 1e-8
