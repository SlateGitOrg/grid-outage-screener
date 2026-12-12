"""Seeded synthetic transmission grid and operating-point sampler.

The grid has 24 buses in three areas and 36 lines: a meshed ring plus chords in each area,
five inter-area ties and two radial spurs (the only lines whose outage islands a bus).
Area 2 is the weakly supported area: long lines, little generation and 0.85 power-factor loads.
Thermal ratings are set from the grid's own worst N-1 flows at peak load, so a rating is a
property of the grid, not of any later train/test split.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SLACK, PV, PQ = 0, 1, 2
WEAK_AREA = 2
BASE_MVA = 100.0

# (from, to, kind) with kind in {"ring", "chord", "spur", "tie"}.
_AREA_BUSES = {0: range(0, 8), 1: range(8, 16), 2: range(16, 24)}
_EDGES: list[tuple[int, int, str]] = (
    [(i, i + 1, "ring") for i in range(0, 6)]
    + [(6, 0, "ring"), (1, 4, "chord"), (2, 5, "chord"), (3, 7, "spur")]
    + [(i, i + 1, "ring") for i in range(8, 14)]
    + [(14, 8, "ring"), (9, 12, "chord"), (10, 13, "chord"), (11, 15, "spur")]
    + [(i, i + 1, "ring") for i in range(16, 23)]
    + [(23, 16, "ring"), (16, 20, "chord"), (17, 21, "chord"), (18, 22, "chord")]
    + [(6, 8, "tie"), (4, 13, "tie"), (10, 17, "tie"), (14, 21, "tie"), (1, 22, "tie")]
)
_PV_SHARE = {3: 0.18, 9: 0.20, 12: 0.17, 18: 0.12, 21: 0.12}


@dataclass
class Grid:
    """Network data in per unit on `base_mva`; ratings in MVA."""

    n_bus: int
    bus_type: np.ndarray
    v_set: np.ndarray
    line_from: np.ndarray
    line_to: np.ndarray
    r: np.ndarray
    x: np.ndarray
    b: np.ndarray
    rating_mva: np.ndarray
    bus_shunt_b: np.ndarray
    base_mva: float = BASE_MVA
    bus_area: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    base_load_mw: np.ndarray = field(default_factory=lambda: np.zeros(0))
    load_pf: np.ndarray = field(default_factory=lambda: np.zeros(0))
    gen_share: np.ndarray = field(default_factory=lambda: np.zeros(0))
    spur_lines: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    @property
    def n_line(self) -> int:
        return len(self.line_from)

    @property
    def slack_bus(self) -> int:
        return int(np.flatnonzero(self.bus_type == SLACK)[0])

    @property
    def line_area(self) -> np.ndarray:
        """Area of a line when both ends share it, otherwise -1 (inter-area tie)."""
        if len(self.bus_area) == 0:
            return np.full(self.n_line, -1)
        fa, ta = self.bus_area[self.line_from], self.bus_area[self.line_to]
        return np.where(fa == ta, fa, -1)

    def diameter(self) -> int:
        """Longest shortest path, in lines, between any two buses."""
        n = self.n_bus
        dist = np.full((n, n), n + 1, dtype=int)
        np.fill_diagonal(dist, 0)
        dist[self.line_from, self.line_to] = 1
        dist[self.line_to, self.line_from] = 1
        for k in range(n):
            dist = np.minimum(dist, dist[:, k : k + 1] + dist[k : k + 1, :])
        return int(dist.max())

    def to_dict(self) -> dict:
        out: dict = {"base_mva": self.base_mva, "n_bus": self.n_bus}
        for name in (
            "bus_type",
            "v_set",
            "line_from",
            "line_to",
            "r",
            "x",
            "b",
            "rating_mva",
            "bus_shunt_b",
            "bus_area",
            "base_load_mw",
            "load_pf",
            "gen_share",
            "spur_lines",
        ):
            out[name] = getattr(self, name).tolist()
        return out

    @classmethod
    def from_dict(cls, d: dict) -> Grid:
        ints = {"bus_type", "line_from", "line_to", "bus_area", "spur_lines"}
        kwargs = {}
        for name in (
            "bus_type",
            "v_set",
            "line_from",
            "line_to",
            "r",
            "x",
            "b",
            "rating_mva",
            "bus_shunt_b",
            "bus_area",
            "base_load_mw",
            "load_pf",
            "gen_share",
            "spur_lines",
        ):
            kwargs[name] = np.asarray(d[name], dtype=int if name in ints else float)
        return cls(n_bus=int(d["n_bus"]), base_mva=float(d["base_mva"]), **kwargs)


@dataclass
class OperatingPoints:
    """Per-bus MW/MVAr loads and MW generation for a batch of operating points."""

    scale: np.ndarray
    p_load_mw: np.ndarray
    q_load_mvar: np.ndarray
    p_gen_mw: np.ndarray

    def __len__(self) -> int:
        return len(self.scale)

    def injections_pu(self, grid: Grid, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Net P and Q injections in per unit (slack P and PV Q are placeholders, set to 0)."""
        p = (self.p_gen_mw[index] - self.p_load_mw[index]) / grid.base_mva
        q = -self.q_load_mvar[index] / grid.base_mva
        p = np.where(grid.bus_type == SLACK, 0.0, p)
        q = np.where(grid.bus_type == PQ, q, 0.0)
        return p, q


def _build_structure(seed: int) -> Grid:
    rng = np.random.default_rng(seed)
    n = 24
    bus_area = np.repeat([0, 1, 2], 8)
    bus_type = np.full(n, PQ, dtype=int)
    bus_type[0] = SLACK
    for bus in _PV_SHARE:
        bus_type[bus] = PV
    v_set = np.ones(n)
    v_set[0] = 1.04
    for bus in _PV_SHARE:
        v_set[bus] = rng.uniform(1.02, 1.035)

    frm = np.array([e[0] for e in _EDGES])
    to = np.array([e[1] for e in _EDGES])
    kinds = [e[2] for e in _EDGES]
    area_of = np.where(bus_area[frm] == bus_area[to], bus_area[frm], -1)
    x = np.empty(len(_EDGES))
    for i, kind in enumerate(kinds):
        if area_of[i] == WEAK_AREA:
            x[i] = rng.uniform(0.10, 0.18)  # long lines
        elif kind == "tie":
            x[i] = rng.uniform(0.06, 0.10)
        elif kind == "spur":
            x[i] = rng.uniform(0.05, 0.08)
        else:
            x[i] = rng.uniform(0.04, 0.09)
    r = x / rng.uniform(5.0, 10.0, len(x))
    b = x * rng.uniform(0.3, 0.6, len(x))

    base_load = rng.uniform(40.0, 100.0, n)
    base_load[bus_type != PQ] = rng.uniform(20.0, 50.0, int((bus_type != PQ).sum()))
    pf = rng.uniform(0.90, 0.98, n)
    pf[bus_area == WEAK_AREA] = 0.85
    gen_share = np.zeros(n)
    for bus, share in _PV_SHARE.items():
        gen_share[bus] = share
    shunt = np.zeros(n)
    for bus in (17, 19, 20, 22, 23):  # capacitor banks in the weak area
        shunt[bus] = 0.20
    spur_lines = np.array([i for i, k in enumerate(kinds) if k == "spur"])
    return Grid(
        n_bus=n,
        bus_type=bus_type,
        v_set=v_set,
        line_from=frm,
        line_to=to,
        r=r,
        x=x,
        b=b,
        rating_mva=np.full(len(x), 1e6),
        bus_shunt_b=shunt,
        bus_area=bus_area,
        base_load_mw=base_load,
        load_pf=pf,
        gen_share=gen_share,
        spur_lines=spur_lines,
    )


def _daily_shape(hour: np.ndarray) -> np.ndarray:
    """Smooth daily load curve in [0, 1]: trough near 04:00, peak near 16:00."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * (hour - 4.0) / 24.0)


def sample_operating_points(grid: Grid, n: int, seed: int) -> OperatingPoints:
    """Draw `n` operating points: daily shape scaled 0.7-1.15, plus area and bus noise."""
    rng = np.random.default_rng(seed)
    hours = (np.arange(n) + rng.uniform(0, 1, n)) * 24.0 / n
    hours = rng.permutation(hours)
    scale = 0.7 + 0.45 * np.clip(_daily_shape(hours) + rng.normal(0, 0.05, n), 0.0, 1.0)
    n_area = 3
    area_noise = rng.normal(1.0, 0.04, (n, n_area))[:, grid.bus_area]
    bus_noise = rng.normal(1.0, 0.03, (n, grid.n_bus))
    p_load = grid.base_load_mw[None, :] * scale[:, None] * area_noise * bus_noise
    q_load = p_load * np.tan(np.arccos(grid.load_pf))[None, :]
    total = p_load.sum(axis=1, keepdims=True)
    p_gen = np.where(grid.gen_share[None, :] > 0, total * grid.gen_share[None, :], 0.0)
    return OperatingPoints(scale=scale, p_load_mw=p_load, q_load_mvar=q_load, p_gen_mw=p_gen)


def _nominal_injections(grid: Grid, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free injections (pu) with every load at `scale` times its base value."""
    p_load = grid.base_load_mw * scale
    ops = OperatingPoints(
        scale=np.array([scale]),
        p_load_mw=p_load[None, :],
        q_load_mvar=(p_load * np.tan(np.arccos(grid.load_pf)))[None, :],
        p_gen_mw=np.where(grid.gen_share > 0, p_load.sum() * grid.gen_share, 0.0)[None, :],
    )
    return ops.injections_pu(grid, 0)


def build_grid(
    seed: int = 7,
    peak_scale: float = 1.1,
    base_margin_scale: float = 1.3,
    headroom: tuple = (0.85, 1.15),
) -> Grid:
    """Build the grid and set thermal ratings from worst-case N-1 flows at `peak_scale`.

    Each line's rating is its worst N-1 apparent flow at peak load divided by a per-line
    factor drawn from `headroom` (a factor above 1 leaves the line overloadable at peak). No
    line is ever left overloadable with every line in service: its rating is at least 5 % above
    the intact-network flow at `base_margin_scale`, so every overload is caused by an outage.
    """
    from grid_outage_screener.acpf import solve_ac

    grid = _build_structure(seed)
    rng = np.random.default_rng(seed + 1)
    p_inj, q_inj = _nominal_injections(grid, peak_scale)
    worst = np.zeros(grid.n_line)
    for outage in [-1, *range(grid.n_line)]:
        in_service = np.ones(grid.n_line, dtype=bool)
        if outage >= 0:
            in_service[outage] = False
        res = solve_ac(grid, p_inj, q_inj, in_service)
        if res.converged:
            worst = np.maximum(worst, np.nan_to_num(res.s_max_mva, nan=0.0))
    p_hi, q_hi = _nominal_injections(grid, base_margin_scale)
    intact = np.nan_to_num(solve_ac(grid, p_hi, q_hi).s_max_mva, nan=0.0)
    factor = rng.uniform(headroom[0], headroom[1], grid.n_line)
    rating = np.maximum(worst / factor, 1.05 * intact)
    grid.rating_mva = np.maximum(np.round(rating / 5.0) * 5.0, 40.0)
    return grid
