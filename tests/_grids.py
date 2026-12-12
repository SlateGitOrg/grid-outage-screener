"""Small hand-made networks for the solver tests."""

from __future__ import annotations

import numpy as np

from grid_outage_screener.grid import PQ, PV, SLACK, Grid


def three_bus(b: float = 0.0, shunt: float = 0.0, r_scale: float = 1.0) -> Grid:
    """Slack bus 0, PV bus 1, PQ bus 2, joined in a triangle (per unit, 100 MVA base).

    Series impedances: 0-1 is 0.02+j0.06, 1-2 is 0.03+j0.09, 0-2 is 0.025+j0.075.
    """
    return Grid(
        n_bus=3,
        bus_type=np.array([SLACK, PV, PQ]),
        v_set=np.array([1.02, 1.01, 1.0]),
        line_from=np.array([0, 1, 0]),
        line_to=np.array([1, 2, 2]),
        r=np.array([0.02, 0.03, 0.025]) * r_scale,
        x=np.array([0.06, 0.09, 0.075]),
        b=np.full(3, b),
        rating_mva=np.array([100.0, 100.0, 100.0]),
        bus_shunt_b=np.full(3, shunt),
    )
