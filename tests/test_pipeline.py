from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock, call

import pandas as pd
import pytest

from stormcast import build_dataset, catalog, pipeline
from stormcast.ingest import himawari, radar
from stormcast.process import himawari_grid, radar_cappi


def test_run_day_filters_inputs_and_pairs_across_midnight(offline_config, monkeypatch):
    cfg = replace(offline_config, himawari=replace(offline_config.himawari, keep_raw=False))
    day = date(2025, 8, 2)
    nominal = pd.Timestamp("2025-08-02 00:00")
    obs = nominal + pd.Timedelta(minutes=1)
    raw_dir = cfg.paths.bronze / "himawari" / "2025" / "08" / "02"
    raw_dir.mkdir(parents=True)
    for name in ("b.dat", "a.dat", "failed.dat"):
        (raw_dir / name).touch()
    satpy_tmp = cfg.paths.cache / "satpy_tmp"
    satpy_tmp.mkdir(parents=True)
    (satpy_tmp / "decompressed.dat").touch()
    download = pd.DataFrame(
        {
            "nominal_time": [nominal] * 3,
            "local_path": [
                (raw_dir / name).relative_to(cfg.paths.root).as_posix() for name in ("b.dat", "a.dat", "failed.dat")
            ],
            "status": ["cached", "downloaded", "error: missing file"],
        }
    )
    radar_index = pd.DataFrame(
        {
            "path": ["good.vol", "bad.vol"],
            "scan_time": [nominal + pd.Timedelta(minutes=10), obs],
            "status": ["ok", "error"],
        }
    )
    previous_radar = pd.DataFrame(
        {
            "scan_time": [nominal - pd.Timedelta(minutes=1), nominal - pd.Timedelta(seconds=30)],
            "silver_path": ["previous.nc", "bad.nc"],
            "status": ["ok", "bad"],
        }
    )
    catalog.write_partition(radar_index, cfg.paths.catalog, pipeline.T_RADAR_INDEX, day)
    catalog.write_partition(previous_radar, cfg.paths.catalog, pipeline.T_RADAR_FRAMES, day - timedelta(days=1))
    steps = Mock()
    steps.download.return_value = download
    steps.sat.return_value = {"nominal_time": nominal, "obs_time": obs, "silver_path": "sat.nc", "status": "ok"}
    steps.radar.return_value = {
        "scan_time": nominal + pd.Timedelta(minutes=10),
        "silver_path": "current.nc",
        "status": "ok",
    }
    monkeypatch.setattr(himawari, "download_day", steps.download)
    monkeypatch.setattr(himawari_grid, "process_timestep", steps.sat)
    monkeypatch.setattr(radar_cappi, "process_file", steps.radar)

    pipeline.run_day(cfg, day)

    assert steps.mock_calls == [
        call.download(cfg, day),
        call.sat(cfg, nominal, [str(raw_dir / "a.dat"), str(raw_dir / "b.dat")]),
        call.radar(cfg, "good.vol", nominal + pd.Timedelta(minutes=10)),
    ]
    stored_raw = catalog.read_table(cfg.paths.catalog, pipeline.T_HIMAWARI_RAW, [day])
    assert stored_raw["status"].tolist() == download["status"].tolist()
    pairs = catalog.read_table(cfg.paths.catalog, pipeline.T_PAIRS, [day])
    assert pairs[["time", "sat_path", "radar_path", "dt_seconds"]].to_dict("records") == [
        {"time": nominal, "sat_path": "sat.nc", "radar_path": "previous.nc", "dt_seconds": -120.0}
    ]
    assert not raw_dir.exists()
    assert not satpy_tmp.exists()


def test_radar_index_extracts_and_partitions_dated_volumes(offline_config, tmp_path, monkeypatch):
    cfg = offline_config
    archive = tmp_path / "volumes.zip"
    volumes = pd.DataFrame(
        {
            "path": ["day1.vol", "day2.vol", "undated.vol"],
            "scan_time": pd.to_datetime(["2025-08-01", "2025-08-02", None]),
        }
    )
    steps = Mock()
    steps.index.return_value = volumes
    monkeypatch.setattr(radar, "extract_archive", steps.extract)
    monkeypatch.setattr(radar, "index_radar_files", steps.index)

    assert pipeline.radar_index(cfg, str(archive)) is volumes

    raw_dir = Path(cfg.radar.raw_dir)
    assert steps.mock_calls == [call.extract(archive, raw_dir), call.index(cfg.radar, raw_dir)]
    root = cfg.paths.catalog
    assert catalog.read_table(root, pipeline.T_RADAR_INDEX)["path"].tolist() == ["day1.vol", "day2.vol"]
    assert catalog.read_table(root, pipeline.T_RADAR_INDEX, ["2025-08-02"])["path"].tolist() == ["day2.vol"]


@pytest.mark.parametrize(
    ("build", "hint"), [(pipeline.build, "run align first"), (pipeline.build_sat, "run himawari-process first")]
)
def test_build_rejects_missing_inputs(offline_config, build, hint):
    with pytest.raises(RuntimeError, match=hint):
        build(offline_config)


def test_build_sat_passes_only_ok_frames_in_period(offline_config, monkeypatch):
    cfg = offline_config
    root = cfg.paths.catalog
    table = pipeline.T_HIMAWARI_FRAMES
    catalog.write_partition(
        pd.DataFrame({"status": ["bad", "ok"], "silver_path": ["bad.nc", "good.nc"]}), root, table, "2025-08-01"
    )
    catalog.write_partition(pd.DataFrame({"status": ["ok"], "silver_path": ["outside.nc"]}), root, table, "2025-08-04")
    output = cfg.paths.gold / "satellite.zarr"
    writer = Mock(return_value=output)
    monkeypatch.setattr(build_dataset, "build_sat_zarr", writer)

    assert pipeline.build_sat(cfg) == output

    writer.assert_called_once()
    called_cfg, frames = writer.call_args.args
    assert called_cfg is cfg
    assert frames["silver_path"].tolist() == ["good.nc"]
