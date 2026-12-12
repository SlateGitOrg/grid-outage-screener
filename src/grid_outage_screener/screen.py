"""Two-stage contingency screen.

Stage one scores every contingency with a cheap estimate of its worst line loading (the DC
LODF flows, or the GNN). A contingency is flagged when that score exceeds a threshold. Stage
two runs the exact AC solve on every flagged contingency. Islanding outages are known from
the topology alone, so they are exact-only and always flagged. Whether an AC solve converges is
only known after running it: stage one cannot see it, so a flagged contingency whose exact
solve does not converge is counted as an alarm (never as safe), and a non-converged
contingency that stage one skipped is unknowable to a real screen. The dataset's ground truth
is used only afterwards, to report how many of those slipped through (`skipped_nonconverged`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from grid_outage_screener.acpf import solve_ac
from grid_outage_screener.dataset import ISLANDED, NONCONVERGED, Dataset
from grid_outage_screener.gnn import predict


def calibrate_threshold(scores: np.ndarray, overloaded: np.ndarray, margin: float) -> float:
    """Largest threshold that flags every overloaded contingency, minus `margin`.

    A contingency is flagged when its score is above the threshold, so the largest threshold
    that still flags all overloads is just under the lowest score among them.
    """
    if not overloaded.any():
        raise ValueError("calibration needs at least one overloaded contingency")
    return float(scores[overloaded].min() - margin)


@dataclass
class MissedOverload:
    scenario: int
    op: int
    outage: int
    line: int
    line_area: int
    ac_loading: float
    ac_p_loading: float
    dc_loading: float


@dataclass
class ScreenReport:
    name: str
    threshold: float
    total: int
    flagged: int
    skipped: int
    exact_only: int
    alarms: int  # flagged contingencies whose exact AC solve did not converge
    skipped_nonconverged: int  # skipped contingencies that would not have converged (ground truth)
    overloaded: int
    caught: int
    missed: int
    recall: float
    avoided_share: float
    seconds: float
    flagged_mask: np.ndarray
    missed_overloads: list[MissedOverload] = field(default_factory=list)

    def counts_reconcile(self) -> bool:
        return self.flagged + self.skipped == self.total


def exact_solve(ds: Dataset, scenario: int):
    """Run the AC solve for one contingency from its operating point."""
    grid = ds.grid
    p_inj, q_inj = ds.ops.injections_pu(grid, int(ds.op_idx[scenario]))
    in_service = np.ones(grid.n_line, dtype=bool)
    in_service[ds.outage[scenario]] = False
    return solve_ac(grid, p_inj, q_inj, in_service)


def run_cycle(
    ds: Dataset,
    scenarios: np.ndarray,
    name: str,
    scorer: Callable[[np.ndarray], np.ndarray],
    threshold: float,
    clock: Callable[[], float] = time.perf_counter,
) -> ScreenReport:
    """Screen `scenarios`, run the exact AC solve on what is flagged, and report the outcome.

    `scorer` maps scenario ids to a worst-loading estimate per scenario (NaN where it has no
    estimate, as for islanding outages). Only the topology (islanding) is read before the exact
    stage; convergence is read from the exact solves themselves. Truth for the report comes from
    the dataset's AC solves; the exact stage re-runs them so the cycle time is a real measurement.
    """
    start = clock()
    scores = scorer(scenarios)
    status = ds.status[scenarios]
    exact_only = status == ISLANDED
    flagged = exact_only | (np.nan_to_num(scores, nan=np.inf) > threshold)
    alarms = np.zeros(len(scenarios), dtype=bool)
    for i in np.flatnonzero(flagged & ~exact_only):
        alarms[i] = not exact_solve(ds, int(scenarios[i])).converged
    for i in np.flatnonzero(exact_only):
        exact_solve(ds, int(scenarios[i]))
    seconds = clock() - start

    truth_over = ds.overloaded()[scenarios]
    caught = flagged & truth_over
    missed_mask = ~flagged & truth_over
    missed = [_describe_miss(ds, int(s)) for s in scenarios[missed_mask]]
    n_over = int(truth_over.sum())
    return ScreenReport(
        name=name,
        threshold=float(threshold),
        total=len(scenarios),
        flagged=int(flagged.sum()),
        skipped=int((~flagged).sum()),
        exact_only=int(exact_only.sum()),
        alarms=int(alarms.sum()),
        skipped_nonconverged=int((~flagged & (status == NONCONVERGED)).sum()),
        overloaded=n_over,
        caught=int(caught.sum()),
        missed=int(missed_mask.sum()),
        recall=float(caught.sum() / n_over) if n_over else 1.0,
        avoided_share=float((~flagged).sum() / len(scenarios)),
        seconds=float(seconds),
        flagged_mask=flagged,
        missed_overloads=missed,
    )


def _describe_miss(ds: Dataset, scenario: int) -> MissedOverload:
    line = int(np.nanargmax(ds.loading[scenario]))
    dc = ds.dc_loading[scenario, line]
    return MissedOverload(
        scenario=scenario,
        op=int(ds.op_idx[scenario]),
        outage=int(ds.outage[scenario]),
        line=line,
        line_area=int(ds.grid.line_area[line]),
        ac_loading=float(ds.loading[scenario, line]),
        ac_p_loading=float(ds.p_loading[scenario, line]),
        dc_loading=float(dc) if np.isfinite(dc) else float("nan"),
    )


def dc_scores(ds: Dataset, scenarios: np.ndarray) -> np.ndarray:
    """Worst LODF post-outage loading per scenario (NaN for islanding outages)."""
    block = ds.dc_loading[scenarios]
    with np.errstate(all="ignore"):
        out = np.nanmax(np.where(np.isnan(block), -np.inf, block), axis=1)
    out[~np.isfinite(out)] = np.nan
    return out


def gnn_scores(model, ds: Dataset, scenarios: np.ndarray) -> np.ndarray:
    """Worst GNN-predicted loading per scenario (NaN for islanding outages only)."""
    out = np.full(len(scenarios), np.nan)
    solvable = ds.status[scenarios] != ISLANDED
    if solvable.any():
        pred = predict(model, ds, scenarios[solvable])
        out[solvable] = np.nanmax(pred, axis=1)
    return out
