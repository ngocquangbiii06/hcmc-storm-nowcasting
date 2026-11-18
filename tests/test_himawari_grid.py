import os
import warnings
from dataclasses import replace
from unittest.mock import Mock

import dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from stormcast.process import himawari_grid


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        (
            {
                "start_time": "2025-08-01 00:00",
                "end_time": "2025-08-01 00:10",
                "time_parameters": {
                    "observation_start_time": "2025-08-01 00:04",
                    "observation_end_time": "2025-08-01 00:06",
                },
            },
            "2025-08-01 00:05",
        ),
        ({"start_time": "2025-08-01 00:00", "end_time": "2025-08-01 00:04"}, "2025-08-01 00:02"),
        ({"start_time": "2025-08-01 00:04"}, "2025-08-01 00:04"),
    ],
)
def test_observation_time_uses_scan_midpoint(attrs, expected):
    assert himawari_grid.observation_time(attrs) == pd.Timestamp(expected)


def test_incomplete_timestep_returns_error_without_regridding(offline_config, monkeypatch):
    nominal = pd.Timestamp("2025-08-01 00:00")
    regrid = Mock()
    monkeypatch.setattr(himawari_grid, "regrid_timestep", regrid)

    record = himawari_grid.process_timestep(offline_config, nominal, [])

    assert record["status"] == "error"
    assert record["issues"] == "incomplete timestep: 0/2 files"
    assert pd.isna(record["obs_time"])
    assert not offline_config.paths.silver.exists()
    regrid.assert_not_called()


@pytest.mark.parametrize("keep_raw", [True, False])
def test_process_timestep_writes_and_reuses_silver_frame(offline_config, monkeypatch, keep_raw):
    satpy = pytest.importorskip("satpy")
    cfg = replace(offline_config, himawari=replace(offline_config.himawari, keep_raw=keep_raw))
    nominal = pd.Timestamp("2025-08-01 00:00")
    obs_time = pd.Timestamp("2025-08-01 00:03")
    cfg.paths.bronze.mkdir(parents=True)
    files = [cfg.paths.bronze / f"{band}.DAT.bz2" for band in cfg.himawari.bands]
    for path in files:
        path.touch()
    filenames = [str(path) for path in files]

    bt = np.arange(8, dtype="float64").reshape(2, 2, 2) + 230
    scene = Mock()
    scene.resample.return_value = {
        "B08": xr.DataArray(bt[1]),
        "B13": xr.DataArray(bt[0], attrs={"start_time": "2025-08-01 00:02", "end_time": "2025-08-01 00:04"}),
    }

    def scene_factory(**kwargs):
        assert dask.config.get("scheduler") == "synchronous"
        assert satpy.config.get("tmp_dir") == str(cfg.paths.cache / "satpy_tmp")
        return scene

    make_scene = Mock(side_effect=scene_factory)
    monkeypatch.setattr(satpy, "Scene", make_scene)

    with warnings.catch_warnings():
        first = himawari_grid.process_timestep(cfg, nominal, filenames)
    second = himawari_grid.process_timestep(cfg, nominal, filenames)

    make_scene.assert_called_once_with(reader="ahi_hsd", filenames=filenames)
    scene.load.assert_called_once_with(["B13", "B08"], calibration="brightness_temperature")
    scene.resample.assert_called_once()
    assert scene.resample.call_args.args[0].shape == (2, 2)
    assert scene.resample.call_args.kwargs == {
        "resampler": cfg.himawari.resampler,
        "cache_dir": str(cfg.paths.cache / "resample" / f"pid{os.getpid()}"),
    }
    assert first["status"] == "ok"
    assert first["obs_time"] == obs_time
    assert first["n_files"] == 2
    assert first["silver_path"] == "silver/himawari/2025-08-01/him_20250801_0000.nc"
    assert second == first
    output = cfg.paths.root / first["silver_path"]
    with xr.open_dataset(output) as ds:
        assert ds["bt"].dims == ("band", "y", "x")
        assert ds["bt"].dtype == np.float32
        assert ds["bt"].attrs["units"] == "K"
        assert ds["band"].values.tolist() == ["B13", "B08"]
        assert ds["y"].values.tolist() == [500.0, -500.0]
        assert ds.attrs["obs_time"] == str(obs_time)
        np.testing.assert_array_equal(ds["bt"].values, bt)
    assert not output.with_suffix(".tmp").exists()
    assert [path.exists() for path in files] == [keep_raw, keep_raw]
