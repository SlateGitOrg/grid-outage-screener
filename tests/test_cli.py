from __future__ import annotations

import json
import re

import pytest

from grid_outage_screener.cli import build_parser, main
from grid_outage_screener.dataset import load_dataset, save_dataset
from grid_outage_screener.gnn import save_model
from grid_outage_screener.grid import Grid


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)).strip()


@pytest.fixture(scope="module")
def workdir(tmp_path_factory, dataset, model):
    path = tmp_path_factory.mktemp("cli")
    assert main(["build-grid", "--out", str(path / "grid.json")]) == 0
    save_dataset(dataset, str(path / "scenarios.npz"))
    save_model(model, str(path / "model.pt"))
    return path


def _args(workdir, *extra):
    return [
        *extra,
        "--grid",
        str(workdir / "grid.json"),
        "--data",
        str(workdir / "scenarios.npz"),
        "--model",
        str(workdir / "model.pt"),
    ]


def test_build_grid_writes_a_loadable_grid_and_says_what_it_built(tmp_path, capsys):
    out = tmp_path / "g.json"
    assert main(["build-grid", "--seed", "7", "--out", str(out)]) == 0
    text = _clean(capsys.readouterr().out)
    assert "24 buses, 36 lines, diameter 6" in text
    data = json.loads(out.read_text())
    assert data["n_bus"] == 24 and len(data["x"]) == 36


def test_simulate_and_train_run_end_to_end_on_a_small_case(tmp_path, capsys):
    grid, data, model = (str(tmp_path / n) for n in ("grid.json", "s.npz", "m.pt"))
    assert main(["build-grid", "--out", grid]) == 0
    capsys.readouterr()
    code = main(
        ["simulate", "--grid", grid, "--out", data]
        + ["--train-points", "6", "--val-points", "3", "--test-points", "3"]
    )
    assert code == 0
    text = _clean(capsys.readouterr().out)
    assert "train: 144 scenarios" in text  # 6 points x 24 seen outages
    assert "val: 36 scenarios" in text and "test: 36 scenarios" in text
    code = main(["train", "--grid", grid, "--data", data, "--epochs", "2", "--out", model])
    assert code == 0
    text = _clean(capsys.readouterr().out)
    assert "epoch 2 loss" in text and "test loading MAE:" in text
    assert (tmp_path / "m.pt").stat().st_size > 0


def test_screen_prints_the_gnn_outcome_and_the_threshold(workdir, capsys):
    assert main(_args(workdir, "screen")) == 0
    text = _clean(capsys.readouterr().out)
    assert "Test cycle: 360 contingencies, 32 with an overloaded line" in text
    assert "GNN threshold" in text and "fixed on validation" in text
    assert "recall 1.000" in text
    assert "Missed by the GNN screen: none" in text


def test_report_lists_all_screens_and_what_each_missed(workdir, capsys):
    assert main(_args(workdir, "report")) == 0
    text = _clean(capsys.readouterr().out)
    for name in ("DC at 1.0", "DC with margin 0.15", "GNN (validation-calibrated)"):
        assert name in text
    assert "Missed by DC at 1.0 op outage line area" in text
    assert "Missed by GNN (validation-calibrated): none" in text


def test_report_accepts_a_different_dc_margin(workdir, capsys):
    assert main(_args(workdir, "report", "--dc-margin", "0.30")) == 0
    text = _clean(capsys.readouterr().out)
    assert "DC with margin 0.30" in text
    assert "Missed by DC with margin 0.30: none" in text


def test_screen_reports_a_clear_error_when_validation_has_no_overload(tmp_path, capsys):
    grid, data, model = (str(tmp_path / n) for n in ("grid.json", "s.npz", "m.pt"))
    main(["build-grid", "--out", grid])
    main(
        ["simulate", "--grid", grid, "--out", data, "--seed", "1", "--train-points", "3"]
        + ["--val-points", "1", "--test-points", "1"]
    )
    with open(grid, encoding="utf-8") as fh:
        ds = load_dataset(Grid.from_dict(json.load(fh)), data)
    assert not ds.overloaded()[ds.select("val")].any()  # the precondition this test relies on
    main(["train", "--grid", grid, "--data", data, "--epochs", "1", "--out", model])
    capsys.readouterr()
    code = main(["screen", "--grid", grid, "--data", data, "--model", model])
    captured = capsys.readouterr()
    assert code == 2
    assert "at least one overloaded contingency" in captured.err
    assert "Test cycle" not in captured.out


def test_parser_requires_a_command_and_exposes_the_five_commands():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
    for command in ("build-grid", "simulate", "train", "screen", "report"):
        assert parser.parse_args([command]).command == command


def test_missing_input_files_give_a_clear_error_not_a_traceback(workdir, tmp_path, capsys):
    gone = str(tmp_path / "nope")
    for command in ("simulate", "train", "screen", "report"):
        assert main([command, "--grid", gone]) == 2
        err = capsys.readouterr().err
        assert err.startswith("error:") and "nope" in err
    args = _args(workdir, "screen")
    args[args.index("--model") + 1] = gone
    assert main(args) == 2
    assert "error:" in capsys.readouterr().err
    train = ["train", "--grid", str(workdir / "grid.json"), "--data", gone]
    assert main(train) == 2
    assert "error:" in capsys.readouterr().err
