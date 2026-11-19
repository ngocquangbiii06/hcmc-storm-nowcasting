import json
import math
import random
import sys
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from stormcast.config import load_config
from stormcast.ml.baselines import persistence

torch = pytest.importorskip("torch")

from stormcast.ml import train, train_nowcast, training  # noqa: E402


@pytest.fixture
def training_config(offline_config, tmp_path, monkeypatch):
    split = {
        name: [day.isoformat(), day.isoformat()]
        for name, day in zip(("train", "val", "test"), offline_config.period.days(), strict=True)
    }
    cfg = replace(
        offline_config,
        himawari=replace(offline_config.himawari, bands=("B08", "B13"), segments=[4]),
        ml=replace(
            offline_config.ml, split=split, input_steps=2, lead_steps=1, batch_size=1, output_dir=str(tmp_path), seed=17
        ),
    )
    times = [t for day in cfg.period.days() for t in pd.date_range(day, periods=4, freq="10min")]
    base = np.tile(np.array([200, 202, 204, 206], dtype=np.float32), 3).reshape(-1, 1, 1, 1)
    bt = base + np.array([[0, 15], [30, 45]], dtype=np.float32)
    data = xr.Dataset(
        {
            "bt": (("time", "band", "y", "x"), np.concatenate((bt, 2 * bt - 210), axis=1)),
            "dbz": (("time", "y", "x"), np.where(bt[:, 0] <= 225, 50, 10).astype("float32")),
        },
        coords={"time": times, "band": ["B13", "B08"]},
    )
    monkeypatch.setattr(xr, "open_zarr", Mock(return_value=data))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return cfg


def tiny_model(in_channels, out_channels, *, base, sigmoid_output=True):
    layer = torch.nn.Conv2d(in_channels, out_channels, kernel_size=1)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    return torch.nn.Sequential(layer, torch.nn.Sigmoid()) if sigmoid_output else layer


def assert_run_metadata(metrics, cfg, metrics_path, windows, task, max_train_batches=None):
    assert metrics["bands"] == ["B13", "B08"]
    assert metrics["windows"] == dict.fromkeys(("train", "val", "test"), windows)
    assert len(metrics["band_mean"]) == len(metrics["band_std"]) == 2
    assert all(isinstance(value, float) for value in metrics["band_mean"] + metrics["band_std"])
    assert all(value > 0 for value in metrics["band_std"])
    assert metrics["band_mean"] == pytest.approx([225.5, 241.0])
    assert metrics["band_std"][1] == pytest.approx(2 * metrics["band_std"][0])
    assert metrics["torch_version"] == torch.__version__
    assert metrics["seed"] == cfg.ml.seed
    commit = metrics["git_commit"]
    assert commit is None or (len(commit) in (40, 64) and int(commit, 16) >= 0)
    assert load_config(metrics_path.with_name("config.yaml")) == replace(
        cfg, ml=replace(cfg.ml, task=task, epochs=1, max_train_batches=max_train_batches)
    )


def test_start_run_accepts_seed_above_numpy_legacy_limit(offline_config, tmp_path):
    seed = 2**32
    cfg = replace(offline_config, ml=replace(offline_config.ml, seed=seed, output_dir=str(tmp_path)))
    random_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            run = training.start_run(cfg)
            assert random.random() == random.Random(seed).random()
            assert np.random.random() == np.random.RandomState(0).random_sample()
            assert torch.initial_seed() == seed
    finally:
        random.setstate(random_state)
        np.random.set_state(numpy_state)

    assert load_config(run / "config.yaml").ml.seed == seed


def test_git_commit_only_reports_the_source_checkout(tmp_path, monkeypatch):
    module_path = "stormcast/ml/training.py"
    sha = "a" * 40

    def rev_parse(command, **kwargs):
        values = {"--show-toplevel": tmp_path.as_posix(), "HEAD": sha}
        return Mock(stdout="\n".join(values[arg] for arg in command[2:]) + "\n")

    monkeypatch.setattr(training.subprocess, "run", rev_parse)
    monkeypatch.setattr(training, "__file__", str(tmp_path / ".venv/Lib/site-packages" / module_path))
    assert training.git_commit() is None

    monkeypatch.setattr(training, "__file__", str(tmp_path / "vendor/src" / module_path))
    assert training.git_commit() is None

    monkeypatch.setattr(training, "__file__", str(tmp_path / "src" / module_path))
    assert training.git_commit() == sha


def test_weighted_mse_weights_heavy_echoes_and_masks_invalid_pixels():
    target = torch.tensor([0.125, 0.25, 0.5, 0.625, 1.0])
    pred = target + torch.tensor([1, 2, 3, 4, 99])
    valid = torch.tensor([True, True, True, True, False])

    assert train.weighted_mse(pred, target, valid, max_dbz=80).item() == pytest.approx((1 + 8 + 45 + 160) / 18)
    assert train.weighted_mse(pred, target, torch.zeros_like(valid), max_dbz=80).item() == 0.0


def test_sat_to_radar_trains_one_epoch_on_cpu(training_config, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "load_config", Mock(return_value=training_config))
    monkeypatch.setattr(train, "UNet", tiny_model)
    monkeypatch.setitem(sys.modules, "mlflow", None)

    train.main(["--epochs", "1"])

    (metrics_path,) = tmp_path.glob("*/metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert_run_metadata(metrics, training_config, metrics_path, windows=4, task="sat_to_radar")
    (epoch,) = metrics["history"]
    assert epoch["epoch"] == 1
    assert math.isfinite(epoch["train_loss"]) and epoch["train_loss"] > 0
    assert math.isfinite(metrics["test"]["model_csi@35"])
    assert metrics["test"]["baseline_csi@35"] == 1.0
    state = torch.load(metrics_path.with_name("best.pt"), map_location="cpu", weights_only=True)
    assert torch.count_nonzero(state["0.weight"]).item() > 0


def test_nowcast_trains_one_epoch_and_honors_batch_limit(training_config, tmp_path, monkeypatch):
    def seeded_model(in_ch, out_ch, **kwargs):
        seed = training_config.ml.seed
        assert random.random() == random.Random(seed).random()
        assert np.random.random() == np.random.RandomState(seed).random_sample()
        assert torch.initial_seed() == seed
        return torch.nn.Conv2d(in_ch, out_ch, kernel_size=1)

    monkeypatch.setattr(train_nowcast, "load_config", Mock(return_value=training_config))
    monkeypatch.setattr(train_nowcast, "UNet", seeded_model)
    monkeypatch.setattr(train_nowcast, "optical_flow_forecast", lambda prev, last, leads: persistence(last, leads))
    plot = Mock()
    monkeypatch.setattr(train_nowcast, "plot_skill", plot)
    loss = Mock(wraps=train_nowcast.weighted_l1)
    monkeypatch.setattr(train_nowcast, "weighted_l1", loss)

    train_nowcast.main(["--epochs", "1", "--max-train-batches", "1"])

    loss.assert_called_once()
    (metrics_path,) = tmp_path.glob("nowcast-*/metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    (epoch,) = metrics["history"]
    assert epoch["epoch"] == 1
    assert math.isfinite(epoch["train_loss"]) and epoch["train_loss"] > 0
    assert_run_metadata(metrics, training_config, metrics_path, windows=2, task="sat_nowcast", max_train_batches=1)
    assert set(metrics["test"]) == {"unet", "persistence", "optical_flow"}
    assert set(metrics["test"]["unet"]) == {"+10min"}
    assert metrics["test"]["persistence"]["+10min"]["mae_k"] == pytest.approx(2.0)
    assert math.isfinite(metrics["test"]["unet"]["+10min"]["mae_k"])
    state = torch.load(metrics_path.with_name("best.pt"), map_location="cpu", weights_only=True)
    assert torch.count_nonzero(state["bias"]).item() == 1
    plot.assert_called_once()
    assert plot.call_args.args[2] == metrics_path.with_name("skill_vs_lead.png")

    monkeypatch.setattr(train_nowcast, "load_config", load_config)
    train_nowcast.main(["--config", str(metrics_path.with_name("config.yaml"))])

    assert loss.call_count == 2
    (rerun_path,) = set(tmp_path.glob("nowcast-*/metrics.json")) - {metrics_path}
    rerun_metrics = json.loads(rerun_path.read_text(encoding="utf-8"))
    assert rerun_metrics["band_mean"] == metrics["band_mean"]
    rerun_state = torch.load(rerun_path.with_name("best.pt"), map_location="cpu", weights_only=True)
    torch.testing.assert_close(rerun_state, state, rtol=0, atol=0)
