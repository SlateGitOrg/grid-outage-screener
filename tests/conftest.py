"""Shared fixtures. The dataset and the GNN are built once per session."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from grid_outage_screener.dataset import build_dataset
from grid_outage_screener.gnn import TrainConfig, train_model
from grid_outage_screener.grid import build_grid

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
random.seed(0)
np.random.seed(0)


@pytest.fixture(scope="session")
def grid():
    return build_grid(7)


@pytest.fixture(scope="session")
def dataset(grid):
    return build_dataset(grid)


@pytest.fixture(scope="session")
def model(dataset):
    return train_model(dataset, TrainConfig())
