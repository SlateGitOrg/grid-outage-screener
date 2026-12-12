"""Command line: build-grid, simulate, train, screen, report."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

import torch

from grid_outage_screener.dataset import Dataset, build_dataset, load_dataset, save_dataset
from grid_outage_screener.gnn import (
    LoadingGNN,
    TrainConfig,
    load_model,
    loading_mae,
    save_model,
    train_model,
)
from grid_outage_screener.grid import Grid, build_grid
from grid_outage_screener.report import (
    DC_MARGIN,
    GNN_MARGIN,
    compare_screens,
    format_missed,
    format_report,
    format_table,
)


def _setup_torch() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def _load_grid(path: str) -> Grid:
    with open(path, encoding="utf-8") as fh:
        return Grid.from_dict(json.load(fh))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grid-outage-screener",
        description="N-1 contingency screening with a message-passing GNN.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-grid", help="build the seeded synthetic grid and write it as JSON")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="grid.json")

    p = sub.add_parser("simulate", help="run AC power flow for every operating point x outage")
    p.add_argument("--grid", default="grid.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-points", type=int, default=80)
    p.add_argument("--val-points", type=int, default=20)
    p.add_argument("--test-points", type=int, default=30)
    p.add_argument("--out", default="scenarios.npz")

    p = sub.add_parser("train", help="train the GNN on the seen outages")
    p.add_argument("--grid", default="grid.json")
    p.add_argument("--data", default="scenarios.npz")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--hidden", type=int, default=TrainConfig.hidden)
    p.add_argument("--rounds", type=int, default=TrainConfig.rounds)
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    p.add_argument("--out", default="model.pt")

    for name, help_text in (
        ("screen", "screen the test cycle with the GNN and report the outcome"),
        ("report", "compare DC at 1.0, DC with a margin and the GNN on the test cycle"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--grid", default="grid.json")
        p.add_argument("--data", default="scenarios.npz")
        p.add_argument("--model", default="model.pt")
        p.add_argument("--margin", type=float, default=GNN_MARGIN, help="GNN threshold margin")
        if name == "report":
            p.add_argument("--dc-margin", type=float, default=DC_MARGIN)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_torch()
    try:
        return _dispatch(args)
    except (
        OSError,
        ValueError,
    ) as exc:  # missing files, mismatched grid, no overload to calibrate on
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "build-grid":
        grid = build_grid(args.seed)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(grid.to_dict(), fh)
        print(
            f"wrote {args.out}: {grid.n_bus} buses, {grid.n_line} lines, "
            f"diameter {grid.diameter()}, islanding lines {grid.spur_lines.tolist()}"
        )
        return 0

    grid = _load_grid(args.grid)
    if args.command == "simulate":
        ds = build_dataset(
            grid,
            seed=args.seed,
            n_train=args.train_points,
            n_val=args.val_points,
            n_test=args.test_points,
        )
        save_dataset(ds, args.out)
        over = ds.overloaded()
        print(f"wrote {args.out}: {len(ds)} scenarios")
        for split in ("train", "val", "test"):
            ids = ds.select(split)
            print(f"  {split}: {len(ids)} scenarios, {int(over[ids].sum())} with an overload")
        return 0

    ds = load_dataset(grid, args.data)
    if args.command == "train":
        cfg = TrainConfig(
            hidden=args.hidden, rounds=args.rounds, epochs=args.epochs, seed=args.seed
        )
        model = train_model(ds, cfg, log=lambda e, loss: print(f"epoch {e:3d}  loss {loss:.4f}"))
        save_model(model, args.out)
        for split in ("train", "val", "test"):
            print(f"{split} loading MAE: {loading_mae(model, ds, ds.select(split)):.4f}")
        print(f"wrote {args.out}")
        return 0

    return _run_screens(args, ds, load_model(args.model))


def _run_screens(args: argparse.Namespace, ds: Dataset, model: LoadingGNN) -> int:
    if args.command == "screen":
        cmp = compare_screens(ds, model, gnn_margin=args.margin)
        gnn = cmp.reports[2]
        print(format_table(cmp))
        print(
            f"\nGNN threshold {cmp.gnn_threshold:.3f} (fixed on validation); "
            f"flagged {gnn.flagged} (of which {gnn.exact_only} islanding, {gnn.alarms} alarms), "
            f"skipped {gnn.skipped}, recall {gnn.recall:.3f}"
        )
        print(format_missed(gnn.missed_overloads, "Missed by the GNN screen"))
        return 0
    cmp = compare_screens(ds, model, gnn_margin=args.margin, dc_margin=args.dc_margin)
    sys.stdout.write(format_report(cmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
