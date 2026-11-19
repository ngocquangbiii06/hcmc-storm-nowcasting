"""Regression tests for the round-3 independent review (ingest, process, config, cli, serve)."""

import gzip
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from stormcast import catalog, cli
from stormcast.config import Config, RadarConfig, load_config
from stormcast.ingest import himawari, radar
from stormcast.process.radar_cappi import silver_path


def test_sub_second_radar_volumes_get_distinct_silver_files(offline_config):
    first = silver_path(offline_config, pd.Timestamp("2025-08-01T00:00:00.100000"))
    second = silver_path(offline_config, pd.Timestamp("2025-08-01T00:00:00.800000"))
    assert first != second
    whole = silver_path(offline_config, pd.Timestamp("2025-08-01T00:00:00"))
    assert whole.name == "radar_20250801_000000.nc"


def test_catalog_writers_never_share_a_temp_file(tmp_path, monkeypatch):
    seen = []
    encode = pd.DataFrame.to_parquet

    def spy(frame, path, **kwargs):
        seen.append(path)
        return encode(frame, path, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", spy)
    for value in (1, 2):
        path = catalog.write_partition(pd.DataFrame({"v": [value]}), tmp_path, "t", "2025-08-01")
    assert len(set(seen)) == 2
    assert pd.read_parquet(path).v.tolist() == [2]
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_failed_download_does_not_delete_a_concurrent_download(tmp_path):
    dest = tmp_path / "scan.bz2"

    def finishing(bucket, key, tmp):
        open(tmp, "wb").write(b"complete")
        # another run of the same file fails while this one is still in flight
        failing = SimpleNamespace(download_file=lambda *a: (_ for _ in ()).throw(OSError("interrupted")))
        assert himawari._download_one(failing, "b", "k", dest, 8).startswith("error")

    assert himawari._download_one(SimpleNamespace(download_file=finishing), "b", "k", dest, 8) == "downloaded"
    assert dest.read_bytes() == b"complete"
    assert [p.name for p in tmp_path.iterdir()] == ["scan.bz2"]


def test_filename_offset_is_normalised_to_utc():
    cfg = RadarConfig(filename_time_regex=r"(\d{14}[+]\d{4})", filename_time_format="%Y%m%d%H%M%S%z")
    parsed = radar.time_from_filename("a_20250801010000+0700.uf", cfg)
    assert parsed == datetime(2025, 7, 31, 18, 0)
    assert parsed.tzinfo is None


def test_gzipped_volume_is_indexed_but_tar_gz_archive_is_not(tmp_path):
    pyart = pytest.importorskip("pyart")
    source = open(pyart.testing.UF_FILE, "rb").read()
    (tmp_path / "scan.uf.gz").write_bytes(gzip.compress(source))
    (tmp_path / "bundle.tar.gz").write_bytes(b"not a volume")
    index = radar.index_radar_files(RadarConfig(), tmp_path)
    assert [p.split("\\")[-1].split("/")[-1] for p in index.path] == ["scan.uf.gz"]
    assert index.status.tolist() == ["ok"]


def test_dagster_pairs_depend_on_neighbouring_radar_days():
    pytest.importorskip("dagster")
    from dagster import AssetKey

    from stormcast.orchestration.dagster_defs import daily, defs

    graph = defs.resolve_asset_graph()
    mapping = graph.get_partition_mapping(AssetKey("pairs"), AssetKey("radar_frames"))
    subset = daily.subset_with_partition_keys(["2025-08-02"])
    up = mapping.get_upstream_mapped_partitions_result_for_partitions(subset, daily, daily)
    assert sorted(up.partitions_subset.get_partition_keys()) == ["2025-08-01", "2025-08-02", "2025-08-03"]


@pytest.mark.parametrize(
    "args",
    [["--start", "2025-08-03", "--end", "2025-08-02"], ["--start", ""], ["--end", ""]],
)
def test_cli_rejects_reversed_or_empty_day_range(args, monkeypatch, tmp_path):
    called = []
    monkeypatch.setitem(cli.DAILY_STEPS, "align", lambda cfg, day: called.append(day))
    config = tmp_path / "c.yaml"
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        cli.main(["--config", str(config), "align", *args])
    assert stop.value.code == 2
    assert called == []


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("himawari: {bands: B13}", "himawari.bands"),
        ("himawari: {download_workers: 0}", "himawari.download_workers"),
        ("grid: {resolution_m: .inf}", "grid.resolution_m"),
        ("ml: {bt_thresholds_k: [.nan, 235]}", "ml.bt_thresholds_k"),
    ],
)
def test_config_rejects_values_outside_their_domain(tmp_path, text, field):
    path = tmp_path / "c.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_config(path)


def test_report_counts_only_downloaded_bytes_and_uses_the_configured_cadence(tmp_path, offline_config):
    from dataclasses import replace

    from stormcast import report

    day = "2025-08-01"
    cfg = replace(
        offline_config,
        period=replace(offline_config.period, start=day, end=day),
        quality=replace(offline_config.quality, himawari_freq_minutes=15),
    )
    raw = pd.DataFrame(
        {"size_bytes": [10**9, 2 * 10**9], "segment": [4, 5], "status": ["downloaded", "error: timed out"]}
    )
    sat = pd.DataFrame({"nominal_time": [pd.Timestamp(day)], "status": ["bad"]})
    catalog.write_partition(raw, cfg.paths.catalog, report.T_HIMAWARI_RAW, day)
    catalog.write_partition(sat, cfg.paths.catalog, report.T_HIMAWARI_FRAMES, day)
    text = report.build_report(cfg).read_text(encoding="utf-8")
    assert "1.00 GB on disk" in text
    assert "Missing 15-min timesteps" in text


def test_default_config_still_loads():
    assert isinstance(load_config("configs/default.yaml"), Config)
