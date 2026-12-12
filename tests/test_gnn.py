from __future__ import annotations

import numpy as np
import torch

from grid_outage_screener.dataset import EDGE_DIM, NODE_DIM, build_dataset
from grid_outage_screener.gnn import (
    LoadingGNN,
    TrainConfig,
    load_model,
    loading_mae,
    make_batch,
    predict,
    save_model,
    train_model,
)


def test_message_passing_depth_covers_the_grid_diameter(grid):
    assert LoadingGNN().rounds >= grid.diameter()
    assert TrainConfig().rounds >= grid.diameter()


def test_relabelling_buses_only_permutes_the_line_predictions(dataset, model):
    gb = make_batch(dataset, dataset.select("test")[:3])
    n = dataset.grid.n_bus
    rng = np.random.default_rng(0)
    perm = np.concatenate([rng.permutation(n) + i * n for i in range(3)])  # new label of old node
    inverse = np.argsort(perm)
    node_x = gb.node_x[inverse]  # node `perm[i]` in the relabelled graph is old node i
    edge_index = torch.from_numpy(perm)[gb.edge_index]
    order = torch.from_numpy(np.random.default_rng(1).permutation(edge_index.shape[1]))
    model.eval()
    with torch.no_grad():
        base = model(gb.node_x, gb.edge_index, gb.edge_attr)[:, 0]
        moved = model(node_x, edge_index[:, order], gb.edge_attr[order])[:, 0]
    assert (base[order] - moved).abs().max().item() < 1e-5
    assert base.abs().max().item() > 0.1  # the comparison is not vacuous


def test_batch_drops_exactly_the_outaged_line(dataset):
    ids = dataset.select("test")[:4]
    gb = make_batch(dataset, ids)
    assert gb.edge_index.shape[1] == 4 * (dataset.grid.n_line - 1)
    assert gb.node_x.shape == (4 * dataset.grid.n_bus, NODE_DIM)
    assert gb.edge_attr.shape[1] == EDGE_DIM
    for pos, s in enumerate(ids):
        lines = gb.line[gb.scenario == pos].numpy()
        assert int(dataset.outage[s]) not in lines
        assert len(lines) == dataset.grid.n_line - 1


def test_predictions_are_nan_only_on_the_outaged_line(dataset, model):
    ids = dataset.select("test")[:5]
    pred = predict(model, dataset, ids)
    for row, s in zip(pred, ids, strict=True):
        assert np.isnan(row[dataset.outage[s]])
        assert np.isfinite(np.delete(row, dataset.outage[s])).all()


def test_loading_mae_on_held_out_outages_is_at_most_three_percent(dataset, model):
    for split in ("val", "test"):
        assert loading_mae(model, dataset, dataset.select(split)) <= 0.03


def test_training_fits_the_training_split_better_than_a_constant(dataset, model):
    ids = dataset.select("train")
    ids = ids[dataset.status[ids] == 0]
    truth = dataset.loading[ids]
    ok = ~np.isnan(truth)
    constant = np.abs(truth[ok] - np.mean(truth[ok])).mean()
    assert loading_mae(model, dataset, ids) < constant / 5


def test_same_seed_gives_identical_weights(grid):
    ds = build_dataset(grid, n_train=6, n_val=2, n_test=2)
    cfg = TrainConfig(epochs=2, hidden=16)
    a, b = train_model(ds, cfg), train_model(ds, cfg)
    for (name, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert torch.equal(pa, pb), name
    c = train_model(ds, TrainConfig(epochs=2, hidden=16, seed=1))
    assert not torch.equal(a.node_in[0].weight, c.node_in[0].weight)


def test_save_and_load_keep_predictions(dataset, model, tmp_path):
    path = str(tmp_path / "model.pt")
    save_model(model, path)
    back = load_model(path)
    ids = dataset.select("val")[:6]
    assert np.array_equal(predict(model, dataset, ids), predict(back, dataset, ids), equal_nan=True)
