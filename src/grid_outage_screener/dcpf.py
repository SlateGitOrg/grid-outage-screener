"""DC power flow, PTDF and LODF.

The LODF-based post-outage flows are the linear screen: for any outage that does not island
the network they equal a DC power flow re-solved with that line removed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from grid_outage_screener.acpf import connected_components

if TYPE_CHECKING:
    from grid_outage_screener.grid import Grid

ISLAND_TOL = 1e-9


def _incidence(grid: Grid) -> np.ndarray:
    a = np.zeros((grid.n_line, grid.n_bus))
    a[np.arange(grid.n_line), grid.line_from] = 1.0
    a[np.arange(grid.n_line), grid.line_to] = -1.0
    return a


def _reduced_inverse(grid: Grid, in_service: np.ndarray) -> np.ndarray:
    """Inverse of the slack-reduced B matrix, embedded in an n x n array (slack row/col = 0)."""
    n = grid.n_bus
    bmat = np.zeros((n, n))
    for k in np.flatnonzero(in_service):
        f, t = grid.line_from[k], grid.line_to[k]
        s = 1.0 / grid.x[k]
        bmat[f, f] += s
        bmat[t, t] += s
        bmat[f, t] -= s
        bmat[t, f] -= s
    keep = np.array([i for i in range(n) if i != grid.slack_bus])
    inv = np.zeros((n, n))
    inv[np.ix_(keep, keep)] = np.linalg.inv(bmat[np.ix_(keep, keep)])
    return inv


def dc_flows(grid: Grid, p_inj: np.ndarray, in_service: np.ndarray | None = None) -> np.ndarray:
    """DC line flows in MW. The slack absorbs the imbalance; out-of-service lines carry 0.

    Raises `ValueError` if the in-service lines island the network (found with connected
    components, not from the matrix inverse, which can return garbage when nearly singular).
    """
    if in_service is None:
        in_service = np.ones(grid.n_line, dtype=bool)
    live = np.flatnonzero(in_service)
    comp = connected_components(grid.n_bus, grid.line_from[live], grid.line_to[live])
    if not bool((comp == comp[grid.slack_bus]).all()):
        raise ValueError("network is islanded; DC flow is undefined")
    inv = _reduced_inverse(grid, in_service)
    p = np.asarray(p_inj, dtype=float).copy()
    p[grid.slack_bus] = 0.0
    theta = inv @ p
    flow = (theta[grid.line_from] - theta[grid.line_to]) / grid.x
    return np.where(in_service, flow, 0.0) * grid.base_mva


def ptdf_lodf(grid: Grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (PTDF, LODF, islanding).

    PTDF[l, bus] is the flow change on line l per pu injected at `bus` and withdrawn at the
    slack. LODF[l, k] is the share of line k's pre-outage flow that moves onto line l when k
    is lost (LODF[k, k] = -1). `islanding[k]` is True when losing k disconnects the network;
    its LODF column is NaN.
    """
    a = _incidence(grid)
    inv = _reduced_inverse(grid, np.ones(grid.n_line, dtype=bool))
    ptdf = (a @ inv) / grid.x[:, None]
    h = ptdf @ a.T  # line-to-line transfer
    diag = np.diag(h)
    islanding = (1.0 - diag) < ISLAND_TOL
    denom = np.where(islanding, np.nan, 1.0 - diag)
    lodf = h / denom[None, :]
    lodf[np.arange(grid.n_line), np.arange(grid.n_line)] = -1.0
    lodf[:, islanding] = np.nan
    return ptdf, lodf, islanding


def post_outage_flows(base_flow: np.ndarray, lodf: np.ndarray, outage: int) -> np.ndarray:
    """Post-outage DC flows (MW) from pre-outage flows via LODF; the outaged line reads 0."""
    flow = base_flow + lodf[:, outage] * base_flow[outage]
    flow[outage] = 0.0
    return flow
