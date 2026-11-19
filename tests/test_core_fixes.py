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


def test_pair_frames_accepts_equal_instants_in_different_timezone_representations():
    from stormcast.align import pair_frames

    sat = pd.DataFrame(
        {
            "nominal_time": [pd.Timestamp("2025-08-01 08:00")],
            "obs_time": [pd.Timestamp("2025-08-01 08:04")],  # UTC, naive by the store's convention
            "silver_path": ["sat.nc"],
        }
    )
    radar = pd.DataFrame({"scan_time": [pd.Timestamp("2025-08-01T15:04:00+07:00")], "silver_path": ["radar.nc"]})
    pairs = pair_frames(sat, radar, 5)
    assert len(pairs) == 1 and pairs["dt_seconds"].iloc[0] == 0


def test_missing_timesteps_understands_utc_aware_timestamps():
    from stormcast.quality import missing_timesteps

    times = pd.Series(pd.date_range("2025-08-01", periods=144, freq="10min", tz="UTC"))
    assert len(missing_timesteps(times, "2025-08-01", "2025-08-01", 10)) == 0
    assert len(missing_timesteps(times.iloc[1:], "2025-08-01", "2025-08-01", 10)) == 1


def test_frame_qc_accepts_a_nan_fraction_exactly_at_the_limit():
    from stormcast.quality import check_frame as qc_frame

    values = np.linspace(240, 250, 100)
    values[:5] = np.nan
    assert qc_frame(values.reshape(10, 10), (180, 330), max_nan_fraction=0.05)["status"] == "ok"
    values[5] = np.nan
    assert "too_many_nan" in qc_frame(values.reshape(10, 10), (180, 330), max_nan_fraction=0.05)["issues"]


def test_optical_flow_fill_value_does_not_overflow_in_float16():
    pytest.importorskip("cv2")
    from stormcast.ml.baselines import optical_flow_forecast

    last = np.full((256, 256), 250, dtype="float16")
    last[127, 127] = np.nan
    forecast = optical_flow_forecast(last.copy(), last.copy(), lead_steps=2)
    assert np.isfinite(forecast).all()
    assert np.allclose(forecast, 250.0)


def test_duplicate_frame_times_are_rejected_instead_of_silently_remapped():
    from stormcast.ml.nowcast import window_indices

    times = pd.to_datetime(["2025-08-01 00:00", "2025-08-01 00:10", "2025-08-01 00:10", "2025-08-01 00:20"])
    with pytest.raises(ValueError, match="duplicate"):
        window_indices(times.values, "2025-08-01", "2025-08-01", 2, 1)


def test_appended_store_keeps_its_grid_attributes(offline_config, tmp_path):
    cfg = offline_config
    frames = _frames(cfg, tmp_path, [pd.Timestamp("2025-08-01 00:00"), pd.Timestamp("2025-08-02 00:00")])
    out = build_dataset.build_sat_zarr(cfg, frames, tmp_path / "sat.zarr")
    attrs = xr.open_zarr(out).attrs
    assert {"title", "grid_projection", "grid_resolution_m", "row_order"} <= set(attrs)


def _config_file(tmp_path, **sections):
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(sections), encoding="utf-8")
    return path


def test_default_config_is_valid():
    from stormcast.config import load_config

    assert load_config("configs/default.yaml").ml.input_steps >= 1


@pytest.mark.parametrize(
    ("section", "values", "needle"),
    [
        ("period", {"start": "2025-08-10", "end": "2025-08-01"}, "period"),
        ("period", {"start": "not-a-date"}, "period"),
        ("grid", {"size": 0}, "grid.size"),
        ("grid", {"resolution_m": -1}, "grid.resolution_m"),
        ("quality", {"max_nan_fraction": 1.5}, "max_nan_fraction"),
        ("quality", {"bt_range_k": [340, 170]}, "bt_range_k"),
        ("processing", {"workers": 0}, "workers"),
        ("align", {"tolerance_minutes": -1}, "tolerance_minutes"),
        ("himawari", {"bands": []}, "himawari.bands"),
        ("ml", {"input_steps": 0}, "input_steps"),
        ("ml", {"lead_steps": 0}, "lead_steps"),
        ("ml", {"batch_size": 0}, "batch_size"),
        ("ml", {"lr": 0}, "lr"),
        ("ml", {"epochs": 0}, "epochs"),
        ("ml", {"target_band": "B99"}, "target_band"),
    ],
)
def test_invalid_config_values_fail_fast_with_a_clear_message(tmp_path, section, values, needle):
    from stormcast.config import load_config

    with pytest.raises(ValueError, match=needle):
        load_config(_config_file(tmp_path, **{section: values}))


def test_segment_selection_samples_the_whole_box_not_just_six_points():
    from stormcast.geos import latlon_to_linecol, segment_of_line, segments_for_bbox

    lat_min, lat_max, lon_min, lon_max = 31.4, 32.45, 85.0, 160.0
    segments = set(segments_for_bbox(lat_min, lat_max, lon_min, lon_max))
    for lat in np.linspace(lat_min, lat_max, 21):
        for lon in np.linspace(lon_min, lon_max, 61):
            assert segment_of_line(latlon_to_linecol(float(lat), float(lon))[0]) in segments, (lat, lon)


def test_hcmc_segments_are_unchanged_by_denser_sampling():
    from stormcast.config import GridConfig
    from stormcast.geos import segments_for_bbox
    from stormcast.grid import approx_bbox

    assert segments_for_bbox(*approx_bbox(GridConfig())) == [4, 5]


@pytest.mark.parametrize(
    ("pred", "obs", "expected"),
    [
        ([40, 40], [40, 40], dict(csi=1.0, pod=1.0, far=0.0)),
        ([0, 0], [40, 40], dict(csi=0.0, pod=0.0, far=np.nan)),
        ([40, 40], [0, 0], dict(csi=0.0, pod=np.nan, far=1.0)),
        ([0, 0], [0, 0], dict(csi=np.nan, pod=np.nan, far=np.nan)),
        ([40, 0, 40, 0], [40, 40, 0, 0], dict(csi=1 / 3, pod=0.5, far=0.5)),
    ],
)
def test_contingency_scores_match_hand_computed_tables(pred, obs, expected):
    from stormcast.ml.metrics import Contingency

    table = Contingency()
    table.update(np.array(pred, dtype=float), np.array(obs, dtype=float), 35.0)
    for name, want in expected.items():
        got = getattr(table, name)
        assert (np.isnan(got) and np.isnan(want)) or got == pytest.approx(want), name


def test_contingency_accumulates_across_updates_and_ignores_invalid_pixels():
    from stormcast.ml.metrics import Contingency

    table = Contingency()
    table.update(np.array([40.0, np.nan]), np.array([40.0, 40.0]), 35.0)
    table.update(np.array([0.0, 40.0]), np.array([40.0, np.nan]), 35.0)
    assert (table.hits, table.misses, table.false_alarms) == (1, 1, 0)
    assert table.csi == pytest.approx(0.5)


@pytest.mark.parametrize("window", [1, 3, 5])
def test_fss_is_one_for_identical_fields_and_zero_for_disjoint_ones(window):
    from stormcast.ml.metrics import fss

    field = np.zeros((16, 16))
    field[4:8, 4:8] = 50
    other = np.zeros((16, 16))
    other[12:15, 12:15] = 50
    assert fss(field, field, 35.0, window) == pytest.approx(1.0)
    assert fss(field, other, 35.0, 1) == pytest.approx(0.0)
    assert np.isnan(fss(np.zeros((8, 8)), np.zeros((8, 8)), 35.0, window))
