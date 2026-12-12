"""Build everything from scratch and print the three-screen comparison for the test cycle.

Usage: python scripts/demo.py [--epochs N]
Takes a few minutes on a laptop CPU and writes no files.
"""

from __future__ import annotations

import argparse

import torch

from grid_outage_screener.dataset import build_dataset
from grid_outage_screener.gnn import TrainConfig, loading_mae, train_model
from grid_outage_screener.grid import build_grid
from grid_outage_screener.report import compare_screens, format_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    grid = build_grid(7)
    print(f"grid: {grid.n_bus} buses, {grid.n_line} lines, diameter {grid.diameter()}")
    ds = build_dataset(grid)
    over = ds.overloaded()
    for split in ("train", "val", "test"):
        ids = ds.select(split)
        print(f"{split}: {len(ids)} scenarios, {int(over[ids].sum())} with an overload")
    model = train_model(ds, TrainConfig(epochs=args.epochs))
    print(
        f"test loading MAE on held-out outages: {loading_mae(model, ds, ds.select('test')):.4f}\n"
    )
    print(format_report(compare_screens(ds, model)))


if __name__ == "__main__":
    main()
