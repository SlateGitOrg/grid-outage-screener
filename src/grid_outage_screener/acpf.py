"""Newton-Raphson AC power flow in polar form (NumPy), with analytic Jacobian.

Bus types: 0 slack, 1 PV, 2 PQ. All quantities are per unit on `grid.base_mva`; branch flows
are also returned in MVA. A non-converged solve is reported with `converged=False` and callers
must treat it as an alarm, never as a safe case. A solution with a bus below 0.5 pu (the
collapsed low-voltage branch) counts as non-converged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from grid_outage_screener.grid import Grid

PV_TYPE, PQ_TYPE = 1, 2
V_COLLAPSE = 0.5  # a converged solution with a bus below this pu is the collapsed branch


@dataclass
class ACResult:
    converged: bool
    iterations: int
    max_mismatch: float
    v: np.ndarray  # complex bus voltages; NaN for de-energised buses
    energized: np.ndarray  # bool per bus
    sf_mva: np.ndarray  # complex flow at the from end, NaN for out-of-service lines
    st_mva: np.ndarray
    s_max_mva: np.ndarray  # max(|Sf|, |St|)
    p_max_mva: np.ndarray  # max(|Pf|, |Pt|)
    loading: np.ndarray  # s_max / rating
    p_loading: np.ndarray  # p_max / rating
    losses_mw: float
    slack_p_mw: float
    slack_q_mvar: float
    islanded: bool


def connected_components(n_bus: int, frm: np.ndarray, to: np.ndarray) -> np.ndarray:
    """Component label per bus for the graph with the given (in-service) lines."""
    parent = list(range(n_bus))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(frm.tolist(), to.tolist(), strict=True):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n_bus)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def build_ybus(grid: Grid, in_service: np.ndarray | None = None) -> np.ndarray:
    """Dense bus admittance matrix with line charging split equally between the two ends."""
    if in_service is None:
        in_service = np.ones(grid.n_line, dtype=bool)
    y = np.zeros((grid.n_bus, grid.n_bus), dtype=complex)
    k = np.flatnonzero(in_service)
    f, t = grid.line_from[k], grid.line_to[k]
    ys = 1.0 / (grid.r[k] + 1j * grid.x[k])
    half = 0.5j * grid.b[k]
    np.add.at(y, (f, f), ys + half)
    np.add.at(y, (t, t), ys + half)
    np.add.at(y, (f, t), -ys)
    np.add.at(y, (t, f), -ys)
    y[np.arange(grid.n_bus), np.arange(grid.n_bus)] += 1j * grid.bus_shunt_b
    return y


def _jacobian(ybus: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, ...]:
    """Analytic partial derivatives of the complex power injection S = V conj(Y V)."""
    i_bus = ybus @ v
    vnorm = v / np.abs(v)
    # diag(a) @ M scales rows, M @ diag(a) scales columns; broadcasting avoids dense diagonals.
    inner_a = -ybus * v[None, :]
    inner_a[np.diag_indices_from(inner_a)] += i_bus
    ds_dva = 1j * v[:, None] * np.conj(inner_a)
    ds_dvm = v[:, None] * np.conj(ybus * vnorm[None, :])
    ds_dvm[np.diag_indices_from(ds_dvm)] += np.conj(i_bus) * vnorm
    return ds_dva, ds_dvm


def solve_ac(
    grid: Grid,
    p_inj: np.ndarray,
    q_inj: np.ndarray,
    in_service: np.ndarray | None = None,
    tol: float = 1e-8,
    max_iter: int = 25,
) -> ACResult:
    """Solve the AC power flow for the given net injections (pu).

    Buses cut off from the slack by outages are de-energised (their load is lost) and the
    network that remains is solved; `islanded` is True in that case.
    """
    n, n_line = grid.n_bus, grid.n_line
    if in_service is None:
        in_service = np.ones(n_line, dtype=bool)
    in_service = np.asarray(in_service, dtype=bool)
    live = np.flatnonzero(in_service)
    comp = connected_components(n, grid.line_from[live], grid.line_to[live])
    energized = comp == comp[grid.slack_bus]
    islanded = not bool(energized.all())

    ybus_full = build_ybus(grid, in_service)
    idx = np.flatnonzero(energized)
    ybus = ybus_full[np.ix_(idx, idx)]
    btype = grid.bus_type[idx]
    slack = int(np.flatnonzero(btype == 0)[0])
    pv = np.flatnonzero(btype == PV_TYPE)
    pq = np.flatnonzero(btype == PQ_TYPE)
    pvpq = np.concatenate([pv, pq])
    s_spec = p_inj[idx] + 1j * q_inj[idx]

    vm = np.where(btype == PQ_TYPE, 1.0, grid.v_set[idx])
    va = np.zeros(len(idx))
    v = vm * np.exp(1j * va)
    converged, iterations, max_mis = False, 0, np.inf
    for iterations in range(max_iter + 1):
        mis_s = v * np.conj(ybus @ v) - s_spec
        mis = np.concatenate([mis_s.real[pvpq], mis_s.imag[pq]])
        max_mis = float(np.abs(mis).max()) if len(mis) else 0.0
        if not np.isfinite(max_mis):
            break
        if max_mis < tol:
            # Newton from a flat start can land on the low-voltage branch, which satisfies the
            # equations but is not an operating state: report it as non-converged (an alarm).
            converged = bool(np.abs(v).min() >= V_COLLAPSE)
            break
        if iterations == max_iter:
            break
        ds_dva, ds_dvm = _jacobian(ybus, v)
        jac = np.block(
            [
                [ds_dva.real[np.ix_(pvpq, pvpq)], ds_dvm.real[np.ix_(pvpq, pq)]],
                [ds_dva.imag[np.ix_(pq, pvpq)], ds_dvm.imag[np.ix_(pq, pq)]],
            ]
        )
        try:
            step = np.linalg.solve(jac, -mis)
        except np.linalg.LinAlgError:
            break
        va[pvpq] += step[: len(pvpq)]
        vm[pq] += step[len(pvpq) :]
        v = vm * np.exp(1j * va)

    nan_line = np.full(n_line, np.nan)
    v_full = np.full(n, np.nan, dtype=complex)
    v_full[idx] = v
    sf = np.full(n_line, np.nan, dtype=complex)
    st = np.full(n_line, np.nan, dtype=complex)
    losses = np.nan
    slack_p = slack_q = np.nan
    if converged:
        k = np.flatnonzero(in_service)
        f, t = grid.line_from[k], grid.line_to[k]
        ys = 1.0 / (grid.r[k] + 1j * grid.x[k])
        half = 0.5j * grid.b[k]
        i_f = (ys + half) * v_full[f] - ys * v_full[t]
        i_t = (ys + half) * v_full[t] - ys * v_full[f]
        ok = energized[f] & energized[t]
        sf[k[ok]] = (v_full[f] * np.conj(i_f))[ok] * grid.base_mva
        st[k[ok]] = (v_full[t] * np.conj(i_t))[ok] * grid.base_mva
        losses = float(np.nansum((sf + st).real))
        s_all = v * np.conj(ybus @ v)
        slack_p = float(s_all[slack].real * grid.base_mva)
        slack_q = float(s_all[slack].imag * grid.base_mva)
    s_max = np.maximum(np.abs(sf), np.abs(st)) if converged else nan_line
    p_max = np.maximum(np.abs(sf.real), np.abs(st.real)) if converged else nan_line
    return ACResult(
        converged=converged,
        iterations=iterations,
        max_mismatch=max_mis,
        v=v_full,
        energized=energized,
        sf_mva=sf,
        st_mva=st,
        s_max_mva=s_max,
        p_max_mva=p_max,
        loading=s_max / grid.rating_mva,
        p_loading=p_max / grid.rating_mva,
        losses_mw=losses,
        slack_p_mw=slack_p,
        slack_q_mvar=slack_q,
        islanded=islanded,
    )
