"""Regression tests for the independent core review of 2026-11-19."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from stormcast import build_dataset, catalog, pipeline


def _frames(offline_config, tmp_path, times, bands=None):
    """Write silver files (one per time, bands in the given order) and return catalog rows."""
    cfg_bands = list(bands or offline_config.himawari.bands)
    size = offline_config.grid.size
    rows = []
    for i, t in enumerate(times):
        # Each band is a constant equal to its own band number so that mix-ups are visible.
        bt = np.stack([np.full((size, size), 200.0 + int(b[1:]), dtype="float32") for b in cfg_bands])
        path = tmp_path / f"silver_{i}.nc"
        xr.Dataset({"bt": (("band", "y", "x"), bt)}, coords={"band": cfg_bands}).to_netcdf(path)
        rows.append({"nominal_time": t, "obs_time": t, "silver_path": str(path), "status": "ok"})
    return pd.DataFrame(rows)


def test_gold_is_assembled_by_band_name_not_by_position(offline_config, tmp_path):
    cfg = offline_config
    reordered = list(reversed(cfg.himawari.bands))
    frames = _frames(cfg, tmp_path, [pd.Timestamp("2025-08-01 08:00")], bands=reordered)
    batch = build_dataset._sat_batch(cfg, frames)
    for band in cfg.himawari.bands:
        assert float(batch["bt"].sel(band=band).values[0, 0, 0]) == 200.0 + int(band[1:])


def test_gold_rejects_silver_whose_bands_do_not_match_the_config(offline_config, tmp_path):
    cfg = offline_config
    frames = _frames(cfg, tmp_path, [pd.Timestamp("2025-08-01 08:00")], bands=["B08", "B99"])
    with pytest.raises(ValueError, match="do not match"):
        build_dataset._sat_batch(cfg, frames)


def test_failed_rebuild_keeps_the_previous_store(offline_config, tmp_path):
    cfg = offline_config
    good = _frames(cfg, tmp_path, [pd.Timestamp("2025-08-01 08:00")])
    out = tmp_path / "sat.zarr"
    build_dataset.build_sat_zarr(cfg, good, out)
    before = xr.open_zarr(out)["bt"].values.copy()

    broken = good.assign(silver_path=str(tmp_path / "missing.nc"))
    with pytest.raises(FileNotFoundError):
        build_dataset.build_sat_zarr(cfg, broken, out)
    assert np.array_equal(xr.open_zarr(out)["bt"].values, before)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("sat.zarr.")]


def test_appended_observation_times_keep_one_unit(offline_config, tmp_path):
    cfg = offline_config
    frames = _frames(cfg, tmp_path, [pd.Timestamp("2025-08-01 00:00"), pd.Timestamp("2025-08-02 00:00")])
    frames["obs_time"] = [pd.Timestamp("2025-08-01 00:03:55.123"), pd.Timestamp("2025-08-02 00:03:55.123456")]
    out = build_dataset.build_sat_zarr(cfg, frames, tmp_path / "sat.zarr")
    stored = pd.DatetimeIndex(xr.open_zarr(out)["sat_obs_time"].values)
    assert list(stored.year) == [2025, 2025]
    # Millisecond resolution everywhere: the microsecond tail of the second day is truncated, but the
    # value is still on the right day (not decoded in the wrong unit, which gave the year 1865).
    assert stored[0] == pd.Timestamp("2025-08-01 00:03:55.123")
    assert stored[1] == pd.Timestamp("2025-08-02 00:03:55.123")


@pytest.mark.parametrize("fill", [250.0, np.nan])
def test_band_stats_never_return_unusable_values(fill):
    from stormcast.ml.dataset import band_stats

    rng = np.random.default_rng(0)
    bt = rng.uniform(200, 300, size=(4, 3, 8, 8)).astype("float32")
    bt[:, 1] = fill
    ds = xr.Dataset({"bt": (("time", "band", "y", "x"), bt)})
    if np.isnan(fill):
        with pytest.raises(ValueError, match="band"):
            band_stats(ds, np.arange(4))
        return
    mean, std = band_stats(ds, np.arange(4))
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    assert std[1] == 1.0 and mean[1] == pytest.approx(250.0)


def test_failed_reprocessing_does_not_erase_earlier_silver_rows(offline_config, monkeypatch):
    cfg = replace(offline_config, himawari=replace(offline_config.himawari, keep_raw=True))
    day = date(2025, 8, 1)
    nominal = pd.Timestamp("2025-08-01 08:00")
    previous = pd.DataFrame(
        {"nominal_time": [nominal], "obs_time": [nominal], "silver_path": ["valid.nc"], "status": ["ok"]}
    )
    catalog.write_partition(previous, cfg.paths.catalog, pipeline.T_HIMAWARI_FRAMES, day)
    failed_raw = pd.DataFrame({"nominal_time": [nominal], "local_path": ["x.dat"], "status": ["error: timeout"]})
    catalog.write_partition(failed_raw, cfg.paths.catalog, pipeline.T_HIMAWARI_RAW, day)

    pipeline.himawari_process(cfg, day)
    kept = catalog.read_table(cfg.paths.catalog, pipeline.T_HIMAWARI_FRAMES, [day])
    assert list(kept["status"]) == ["ok"] and list(kept["silver_path"]) == ["valid.nc"]
