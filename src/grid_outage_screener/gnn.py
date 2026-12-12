"""Message-passing network for post-outage line loading, written from scratch.

Every scenario is a small graph: buses are nodes, in-service lines are undirected edges
(an outage simply removes its edge). Edge-conditioned messages are summed into the receiving
node with `index_add_` for K rounds with shared weights, then a symmetric edge readout predicts
the loading |S|/rating of each in-service line. Each edge also carries the DC (LODF) post-outage
loading of its line, so the network learns the AC correction to the linear screen rather than
the whole redistribution. Nothing in the model sees a bus index, so relabelling buses only
permutes the outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from grid_outage_screener.dataset import EDGE_DIM, NODE_DIM, Dataset, edge_features


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_out))


class LoadingGNN(nn.Module):
    def __init__(self, hidden: int = 32, rounds: int = 8):
        super().__init__()
        self.hidden = hidden
        self.rounds = rounds
        self.node_in = _mlp(NODE_DIM, hidden, hidden)
        self.edge_in = _mlp(EDGE_DIM, hidden, hidden)
        # Message from j to i: relu(A h_i + B h_j + C e_ij). The first layer is applied per node
        # and gathered per edge; the output projection is applied once after the sum.
        self.msg_dst = nn.Linear(hidden, hidden)
        self.msg_src = nn.Linear(hidden, hidden, bias=False)
        self.msg_edge = nn.Linear(hidden, hidden, bias=False)
        self.msg_out = nn.Linear(hidden, hidden)
        self.update = _mlp(2 * hidden, hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.readout = _mlp(3 * hidden, hidden, 2)  # |S| loading, and |P| loading as an auxiliary

    def forward(
        self, node_x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        """node_x [N, NODE_DIM], edge_index [2, E] (each line once), edge_attr [E, EDGE_DIM]."""
        h = self.node_in(node_x)
        e = self.edge_in(edge_attr)
        src = torch.cat([edge_index[0], edge_index[1]])
        dst = torch.cat([edge_index[1], edge_index[0]])
        edge_term = self.msg_edge(torch.cat([e, e]))
        for _ in range(self.rounds):
            msg = torch.relu(self.msg_dst(h)[dst] + self.msg_src(h)[src] + edge_term)
            agg = self.msg_out(torch.zeros_like(h).index_add_(0, dst, msg))
            h = self.norm(h + self.update(torch.cat([h, agg], dim=1)))
        hu, hv = h[edge_index[0]], h[edge_index[1]]
        return self.readout(torch.cat([hu + hv, (hu - hv).abs(), e], dim=1))


@dataclass
class GraphBatch:
    node_x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    scenario: torch.Tensor  # batch position of each edge
    line: torch.Tensor  # line id of each edge


def make_batch(ds: Dataset, scenarios: np.ndarray) -> GraphBatch:
    """Stack scenarios into one disjoint graph; edges of the outaged line are dropped."""
    grid = ds.grid
    n, n_line = grid.n_bus, grid.n_line
    b = len(scenarios)
    node_x = torch.from_numpy(ds.node_x[ds.op_idx[scenarios]].reshape(b * n, NODE_DIM))
    mask = np.ones((b, n_line), dtype=bool)
    mask[np.arange(b), ds.outage[scenarios]] = False
    bi, li = np.nonzero(mask)
    frm = grid.line_from[li] + bi * n
    to = grid.line_to[li] + bi * n
    dc = np.nan_to_num(ds.dc_loading[scenarios[bi], li], nan=0.0).astype(np.float32)
    attr = np.concatenate([edge_features(grid)[li], dc[:, None]], axis=1)
    return GraphBatch(
        node_x=node_x,
        edge_index=torch.from_numpy(np.stack([frm, to])).long(),
        edge_attr=torch.from_numpy(attr),
        scenario=torch.from_numpy(bi).long(),
        line=torch.from_numpy(li).long(),
    )


def predict(model: LoadingGNN, ds: Dataset, scenarios: np.ndarray, chunk: int = 128) -> np.ndarray:
    """Predicted loading [len(scenarios), L]; NaN on the outaged line."""
    out = np.full((len(scenarios), ds.grid.n_line), np.nan)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(scenarios), chunk):
            ids = scenarios[start : start + chunk]
            gb = make_batch(ds, ids)
            pred = model(gb.node_x, gb.edge_index, gb.edge_attr)[:, 0].numpy()
            out[start + gb.scenario.numpy(), gb.line.numpy()] = pred
    return out


@dataclass
class TrainConfig:
    hidden: int = 32
    rounds: int = 8
    epochs: int = 40
    batch_size: int = 32
    lr: float = 5e-3
    aux_weight: float = 1.0
    high_weight: float = 2.0
    seed: int = 0


def train_model(ds: Dataset, cfg: TrainConfig, log=None) -> LoadingGNN:
    """Train on the training split only (seen outages); returns the fitted model."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = LoadingGNN(cfg.hidden, cfg.rounds)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    train_ids = ds.select("train")
    train_ids = train_ids[ds.status[train_ids] == 0]
    steps = cfg.epochs * int(np.ceil(len(train_ids) / cfg.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(train_ids)
        total, count = 0.0, 0
        for start in range(0, len(order), cfg.batch_size):
            ids = order[start : start + cfg.batch_size]
            gb = make_batch(ds, ids)
            target = torch.from_numpy(
                ds.loading[ids[gb.scenario.numpy()], gb.line.numpy()].astype(np.float32)
            )
            target_p = torch.from_numpy(
                ds.p_loading[ids[gb.scenario.numpy()], gb.line.numpy()].astype(np.float32)
            )
            out = model(gb.node_x, gb.edge_index, gb.edge_attr)
            pred = out[:, 0]
            weight = 1.0 + cfg.high_weight * (target > 0.8).float()  # near-limit lines count most
            loss = (weight * (pred - target).abs()).mean()
            loss = loss + cfg.aux_weight * (out[:, 1] - target_p).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(target)
            count += len(target)
        if log is not None:
            log(epoch + 1, total / count)
    return model


def loading_mae(model: LoadingGNN, ds: Dataset, scenarios: np.ndarray) -> float:
    """Mean absolute loading error over the in-service lines of solved scenarios."""
    scenarios = scenarios[ds.status[scenarios] == 0]
    pred = predict(model, ds, scenarios)
    truth = ds.loading[scenarios]
    ok = ~np.isnan(truth)
    return float(np.abs(pred[ok] - truth[ok]).mean())


def save_model(model: LoadingGNN, path: str) -> None:
    """Write the weights plus the two sizes needed to rebuild the network."""
    torch.save({"hidden": model.hidden, "rounds": model.rounds, "state": model.state_dict()}, path)


def load_model(path: str) -> LoadingGNN:
    blob = torch.load(path, weights_only=True)
    model = LoadingGNN(blob["hidden"], blob["rounds"])
    model.load_state_dict(blob["state"])
    model.eval()
    return model
