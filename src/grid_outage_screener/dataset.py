"""Scenario dataset: operating points x N-1 outages, with AC ground truth and the DC screen.

Outage lines are split by topology: about 70 % of the non-islanding lines train the model;
the rest are held out and used (with different operating points) for validation and test.
Islanding outages (the radial spurs) are exact-only and sit in the validation and test cycles.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from grid_outage_screener.acpf import solve_ac
from grid_outage_screener.dcpf import dc_flows, post_outage_flows, ptdf_lodf
from grid_outage_screener.grid import PQ, PV, SLACK, Grid, OperatingPoints, sample_operating_points

OK, ISLANDED, NONCONVERGED = 0, 1, 2
TRAIN, VAL, TEST = 0, 1, 2
SPLIT_NAMES = {"train": TRAIN, "val": VAL, "test": TEST}
NODE_DIM = 6
EDGE_DIM = 5  # r, x, b, rating, plus the scenario's LODF post-outage loading of the line


@dataclass
class Dataset:
    grid: Grid
    ops: OperatingPoints
    op_split: np.ndarray  # split id per operating point
    train_lines: np.ndarray
    heldout_lines: np.ndarray
    op_idx: np.ndarray  # per scenario
    outage: np.ndarray
    split: np.ndarray
    status: np.ndarray
    loading: np.ndarray  # [S, L] AC |S|/rating, NaN where out of service or unsolved
    p_loading: np.ndarray  # [S, L] AC |P|/rating
    dc_loading: np.ndarray  # [S, L] LODF post-outage |P|/rating, NaN where unavailable
    node_x: np.ndarray  # [O, N, NODE_DIM] float32

    def __len__(self) -> int:
        return len(self.op_idx)

    def select(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split == SPLIT_NAMES[split])

    def max_loading(self) -> np.ndarray:
        """Per-scenario maximum AC loading (NaN for islanded or non-converged scenarios)."""
        with np.errstate(all="ignore"):
            out = np.nanmax(np.where(np.isnan(self.loading), -np.inf, self.loading), axis=1)
        out[~np.isfinite(out)] = np.nan
        return np.where(self.status == OK, out, np.nan)

    def overloaded(self) -> np.ndarray:
        """True where the AC solve shows any line above its rating (solved scenarios only)."""
        mx = self.max_loading()
        return np.where(np.isnan(mx), False, mx > 1.0)


def node_features(grid: Grid, ops: OperatingPoints) -> np.ndarray:
    """[O, N, NODE_DIM]: P, Q injection (pu), one-hot bus type, voltage set-point offset."""
    n_op = len(ops)
    feats = np.zeros((n_op, grid.n_bus, NODE_DIM), dtype=np.float32)
    for o in range(n_op):
        p, q = ops.injections_pu(grid, o)
        feats[o, :, 0] = p
        feats[o, :, 1] = q
    feats[:, :, 2] = (grid.bus_type == SLACK)[None, :]
    feats[:, :, 3] = (grid.bus_type == PV)[None, :]
    feats[:, :, 4] = (grid.bus_type == PQ)[None, :]
    feats[:, :, 5] = 10.0 * (grid.v_set - 1.0)[None, :]
    return feats


def edge_features(grid: Grid) -> np.ndarray:
    """[L, 4]: static r, x, b and thermal rating, each scaled to order one."""
    return np.stack(
        [
            10.0 * grid.r,
            10.0 * grid.x,
            10.0 * grid.b,
            grid.rating_mva / grid.base_mva / 2.0,
        ],
        axis=1,
    ).astype(np.float32)


def outage_severity(grid: Grid) -> np.ndarray:
    """Label-free severity of each outage: its largest DC loading rise on any other line.

    Evaluated at 1.1x base load from topology and ratings alone (no AC results), so it can order
    the lines before any scenario is simulated.
    """
    _, lodf, islanding = ptdf_lodf(grid)
    p = (grid.gen_share * grid.base_load_mw.sum() - grid.base_load_mw) * 1.1 / grid.base_mva
    base = dc_flows(grid, p)
    severity = np.zeros(grid.n_line)
    for k in np.flatnonzero(~islanding):
        rise = (np.abs(post_outage_flows(base, lodf, k)) - np.abs(base)) / grid.rating_mva
        severity[k] = rise.max()
    return severity


def split_lines(
    grid: Grid, seed: int, train_fraction: float = 0.7
) -> tuple[np.ndarray, np.ndarray]:
    """Split non-islanding lines into training and held-out outages (islanding ones excluded).

    Lines are ranked by `outage_severity` and cut into blocks of ten; each block holds out its
    share at random, so seen and unseen outages cover the whole severity range instead of the
    unseen ones being, by luck, the mildest or the harshest.
    """
    _, _, islanding = ptdf_lodf(grid)
    candidates = np.flatnonzero(~islanding)
    severity = outage_severity(grid)
    ranked = candidates[np.lexsort((candidates, -severity[candidates]))]
    rng = np.random.default_rng(seed)
    held: list[int] = []
    for start in range(0, len(ranked), 10):
        block = ranked[start : start + 10]
        n_held = int(round((1.0 - train_fraction) * len(block)))
        held.extend(rng.permutation(block)[:n_held].tolist())
    heldout = np.sort(np.array(held, dtype=int))
    return np.setdiff1d(candidates, heldout), heldout


def build_dataset(
    grid: Grid,
    seed: int = 0,
    n_train: int = 80,
    n_val: int = 20,
    n_test: int = 30,
    line_seed: int = 0,
) -> Dataset:
    """Simulate every scenario with AC power flow (truth) and the LODF screen."""
    n_ops = n_train + n_val + n_test
    ops = sample_operating_points(grid, n_ops, seed)
    op_split = np.repeat([TRAIN, VAL, TEST], [n_train, n_val, n_test])
    train_lines, heldout = split_lines(grid, line_seed)
    _, lodf, islanding = ptdf_lodf(grid)
    exact_only = np.flatnonzero(islanding)
    eval_lines = np.sort(np.concatenate([heldout, exact_only]))

    op_idx, outage, split = [], [], []
    for o in range(n_ops):
        lines = train_lines if op_split[o] == TRAIN else eval_lines
        for k in lines:
            op_idx.append(o)
            outage.append(int(k))
            split.append(int(op_split[o]))
    n_scen = len(op_idx)
    n_line = grid.n_line
    status = np.zeros(n_scen, dtype=int)
    loading = np.full((n_scen, n_line), np.nan)
    p_loading = np.full((n_scen, n_line), np.nan)
    dc_loading = np.full((n_scen, n_line), np.nan)

    base_dc = {}
    for s in range(n_scen):
        o, k = op_idx[s], outage[s]
        p_inj, q_inj = ops.injections_pu(grid, o)
        if o not in base_dc:
            base_dc[o] = dc_flows(grid, p_inj)
        in_service = np.ones(n_line, dtype=bool)
        in_service[k] = False
        res = solve_ac(grid, p_inj, q_inj, in_service)
        if islanding[k]:
            status[s] = ISLANDED
        elif not res.converged:
            status[s] = NONCONVERGED
        if res.converged:
            loading[s] = res.loading
            p_loading[s] = res.p_loading
        if not islanding[k]:
            flow = post_outage_flows(base_dc[o], lodf, k)
            dc_loading[s] = np.abs(flow) / grid.rating_mva
            dc_loading[s, k] = np.nan
    return Dataset(
        grid=grid,
        ops=ops,
        op_split=op_split,
        train_lines=train_lines,
        heldout_lines=heldout,
        op_idx=np.array(op_idx),
        outage=np.array(outage),
        split=np.array(split),
        status=status,
        loading=loading,
        p_loading=p_loading,
        dc_loading=dc_loading,
        node_x=node_features(grid, ops),
    )


def grid_fingerprint(grid: Grid) -> str:
    """Short hash of everything that defines the grid, stored with the scenarios."""
    blob = json.dumps(grid.to_dict(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def save_dataset(ds: Dataset, path: str) -> None:
    np.savez_compressed(
        path,
        grid_fingerprint=np.array(grid_fingerprint(ds.grid)),
        scale=ds.ops.scale,
        p_load_mw=ds.ops.p_load_mw,
        q_load_mvar=ds.ops.q_load_mvar,
        p_gen_mw=ds.ops.p_gen_mw,
        op_split=ds.op_split,
        train_lines=ds.train_lines,
        heldout_lines=ds.heldout_lines,
        op_idx=ds.op_idx,
        outage=ds.outage,
        split=ds.split,
        status=ds.status,
        loading=ds.loading,
        p_loading=ds.p_loading,
        dc_loading=ds.dc_loading,
    )


def load_dataset(grid: Grid, path: str) -> Dataset:
    """Load saved scenarios; raises `ValueError` if `grid` is not the grid they were built from."""
    z = np.load(path)
    if "grid_fingerprint" not in z.files:
        raise ValueError(f"{path} has no grid fingerprint; re-run simulate")
    if str(z["grid_fingerprint"]) != grid_fingerprint(grid):
        raise ValueError(f"{path} was simulated on a different grid; re-run simulate")
    ops = OperatingPoints(
        scale=z["scale"],
        p_load_mw=z["p_load_mw"],
        q_load_mvar=z["q_load_mvar"],
        p_gen_mw=z["p_gen_mw"],
    )
    return Dataset(
        grid=grid,
        ops=ops,
        op_split=z["op_split"],
        train_lines=z["train_lines"],
        heldout_lines=z["heldout_lines"],
        op_idx=z["op_idx"],
        outage=z["outage"],
        split=z["split"],
        status=z["status"],
        loading=z["loading"],
        p_loading=z["p_loading"],
        dc_loading=z["dc_loading"],
        node_x=node_features(grid, ops),
    )
