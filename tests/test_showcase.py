"""Exercise the offline nowcast showcase with a local Zarr and checkpoint."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("matplotlib")
from PIL import Image  # noqa: E402

from stormcast.config import MLConfig  # noqa: E402
from stormcast.ml.showcase import _band_stats  # noqa: E402
from stormcast.ml.unet import UNet  # noqa: E402

TEST_TIME = "2025-08-28 08:00"
LEAD_STEPS = 6


@pytest.fixture
def showcase_run(tmp_path):
    raw = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    bands = raw["himawari"]["bands"]
    times = pd.date_range("2025-08-01 07:30", periods=10, freq="10min").append(
        pd.date_range("2025-08-28 07:30", periods=10, freq="10min")
    )
    yy, xx = np.mgrid[:32, :32]
    clouds = np.stack([(yy - 16) ** 2 + (xx - (8 + i % 10)) ** 2 <= 16 for i in range(len(times))])
    bt = np.where(clouds[:, None], 210 + np.arange(len(bands))[None, :, None, None], 290).astype("float32")
    store = tmp_path / "sat.zarr"
    xr.Dataset({"bt": (("time", "band", "y", "x"), bt)}, coords={"time": times, "band": bands}).to_zarr(
        store, zarr_format=2
    )
    raw["grid"]["size"] = 32
    raw["ml"].update(
        sat_zarr_path=str(store),
        input_steps=4,
        lead_steps=LEAD_STEPS,
        base_channels=2,
        split={"train": ["2025-08-01", "2025-08-01"], "test": ["2025-08-28", "2025-08-28"]},
    )
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    run = tmp_path / "nowcast-test"
    run.mkdir()
    model = UNet(len(bands) * 4, LEAD_STEPS, base=2, sigmoid_output=False)
    torch.save(model.state_dict(), run / "best.pt")
    return config, run


def _showcase(config, run, time, out):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "stormcast.ml.showcase",
            "--config",
            str(config),
            "--run-dir",
            str(run),
            "--time",
            time,
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        check=False,
    )


@pytest.mark.parametrize("suffix", ["png", "gif"])
def test_showcase_writes_forecast(tmp_path, showcase_run, suffix):
    config, run = showcase_run
    if suffix == "gif":
        # A run with saved statistics can render even if the Zarr has no configured train windows.
        raw = yaml.safe_load(config.read_text(encoding="utf-8"))
        raw["ml"]["split"]["train"] = ["2025-07-01", "2025-07-01"]
        config.write_text(yaml.safe_dump(raw), encoding="utf-8")
        (run / "metrics.json").write_text(json.dumps({"band_mean": [280] * 5, "band_std": [20] * 5}), encoding="utf-8")

    out = tmp_path / f"showcase.{suffix}"
    result = _showcase(config, run, TEST_TIME, out)
    assert result.returncode == 0, result.stderr
    assert out.is_file()
    with Image.open(out) as image:
        assert image.format == suffix.upper()
        if suffix == "gif":
            assert image.n_frames == LEAD_STEPS


def test_showcase_rejects_incomplete_window(tmp_path, showcase_run):
    config, run = showcase_run
    out = tmp_path / "showcase.png"
    result = _showcase(config, run, "2025-08-28 08:10", out)
    assert result.returncode == 2, result.stderr
    assert "no valid test window" in result.stderr.lower()
    assert "2025-08-28 08:10" in result.stderr
    assert not out.exists()


def test_showcase_rejects_mismatched_saved_band_order(tmp_path, showcase_run):
    config, run = showcase_run
    bands = yaml.safe_load(config.read_text(encoding="utf-8"))["himawari"]["bands"]
    saved = {"bands": bands[::-1], "band_mean": [280] * len(bands), "band_std": [20] * len(bands)}
    (run / "metrics.json").write_text(json.dumps(saved), encoding="utf-8")
    out = tmp_path / "showcase.png"

    result = _showcase(config, run, TEST_TIME, out)

    assert result.returncode == 2, result.stderr
    assert "Zarr bands do not match the run" in result.stderr
    assert not out.exists()


def test_showcase_uses_saved_band_statistics(tmp_path):
    saved = {"band_mean": [251.5, 235.0], "band_std": [13.0, 21.5]}
    (tmp_path / "metrics.json").write_text(json.dumps(saved), encoding="utf-8")

    # Neither the Zarr values nor a train split are available to recompute statistics.
    mean, std = _band_stats(xr.Dataset(), MLConfig(), tmp_path)

    np.testing.assert_array_equal(mean, saved["band_mean"])
    np.testing.assert_array_equal(std, saved["band_std"])
