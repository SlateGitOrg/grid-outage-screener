"""Compare screens on the test cycle and format the result as plain text."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from grid_outage_screener.dataset import Dataset
from grid_outage_screener.gnn import LoadingGNN
from grid_outage_screener.screen import (
    MissedOverload,
    ScreenReport,
    calibrate_threshold,
    dc_scores,
    gnn_scores,
    run_cycle,
)

DC_MARGIN = 0.15
GNN_MARGIN = 0.08
TIMING_REPEATS = 3


@dataclass
class Comparison:
    reports: list[ScreenReport]
    gnn_threshold: float
    n_test: int
    n_overloaded: int
    exact_seconds: float


def calibrated_threshold(
    ds: Dataset, scorer: Callable[[np.ndarray], np.ndarray], margin: float
) -> float:
    """Threshold fixed on the validation split only: flags every validation overload, less margin"""
    val = ds.select("val")
    return calibrate_threshold(scorer(val), ds.overloaded()[val], margin)


def compare_screens(
    ds: Dataset,
    model: LoadingGNN,
    gnn_margin: float = GNN_MARGIN,
    dc_margin: float = DC_MARGIN,
    clock: Callable[[], float] = time.perf_counter,
    repeats: int = TIMING_REPEATS,
) -> Comparison:
    """Run the three screens (DC at 1.0, DC with a margin, GNN) over the test cycle.

    Each screen is run `repeats` times and the fastest cycle time is kept, which damps scheduler
    noise on a busy host. Everything except the seconds is identical across repeats.
    """
    test = ds.select("test")

    def gnn(ids: np.ndarray) -> np.ndarray:
        return gnn_scores(model, ds, ids)

    def dc(ids: np.ndarray) -> np.ndarray:
        return dc_scores(ds, ids)

    gnn_threshold = calibrated_threshold(ds, gnn, gnn_margin)

    def timed(name: str, scorer: Callable[[np.ndarray], np.ndarray], threshold: float):
        runs = [run_cycle(ds, test, name, scorer, threshold, clock) for _ in range(repeats)]
        return min(runs, key=lambda r: r.seconds)

    reports = [
        timed("DC at 1.0", dc, 1.0),
        timed(f"DC with margin {dc_margin:.2f}", dc, 1.0 - dc_margin),
        timed("GNN (validation-calibrated)", gnn, gnn_threshold),
    ]
    exact_seconds = timed("all exact", dc, -np.inf).seconds
    return Comparison(
        reports=reports,
        gnn_threshold=gnn_threshold,
        n_test=len(test),
        n_overloaded=reports[0].overloaded,
        exact_seconds=exact_seconds,
    )


def format_table(cmp: Comparison) -> str:
    """One row per screen: overloads caught and missed, AC solves avoided, seconds."""
    head = f"{'screen':<30}{'caught':>8}{'missed':>8}{'AC solves avoided':>20}{'seconds':>10}"
    lines = [
        f"Test cycle: {cmp.n_test} contingencies, {cmp.n_overloaded} with an overloaded line",
        head,
        "-" * len(head),
    ]
    for r in cmp.reports:
        avoided = f"{r.skipped}/{r.total} ({100 * r.avoided_share:.1f}%)"
        lines.append(f"{r.name:<30}{r.caught:>8}{r.missed:>8}{avoided:>20}{r.seconds:>10.3f}")
    lines.append(f"{'exact AC on everything':<30}{'':>8}{'':>8}{'0':>20}{cmp.exact_seconds:>10.3f}")
    return "\n".join(lines)


def format_missed(missed: list[MissedOverload], title: str) -> str:
    if not missed:
        return f"{title}: none"
    rows = [
        title,
        f"{'op':>4}{'outage':>8}{'line':>6}{'area':>6}{'AC |S| load':>13}{'AC |P| load':>13}"
        f"{'DC load':>9}",
    ]
    for m in missed:
        rows.append(
            f"{m.op:>4}{m.outage:>8}{m.line:>6}{m.line_area:>6}{m.ac_loading:>13.3f}"
            f"{m.ac_p_loading:>13.3f}{m.dc_loading:>9.3f}"
        )
    return "\n".join(rows)


def format_report(cmp: Comparison) -> str:
    """The comparison table followed by the overloads each screen missed."""
    parts = [format_table(cmp), ""]
    for r in cmp.reports:
        parts.append(format_missed(r.missed_overloads, f"Missed by {r.name}"))
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"
