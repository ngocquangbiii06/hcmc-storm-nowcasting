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


# --- round 4: training, compare_runs, showcase, dagster report -------------------------------

torch = pytest.importorskip("torch")


def test_thresholds_that_differ_slightly_keep_separate_csi_keys():
    from stormcast.ml.train_nowcast import mean_csi, threshold_key

    assert threshold_key(235) == "235" and threshold_key(220.0) == "220"
    assert threshold_key(234.9999) == "234.9999" != threshold_key(235)
    result = {"unet": {"+10min": {"csi@235K": 0.5, "csi@234.9999K": 1.0}}}
    assert mean_csi(result, 235) == 0.5 and mean_csi(result, 234.9999) == 1.0


def test_mae_is_unknown_not_zero_without_valid_pairs(offline_config):
    from stormcast.ml.train_nowcast import evaluate

    result = evaluate(torch.nn.Identity(), [], offline_config, torch.device("cpu"), 0.0, 1.0, baselines=False)
    lead = result["unet"]["+10min"]
    assert lead["mae_k"] != lead["mae_k"]  # NaN


def test_overlapping_day_splits_are_rejected():
    from stormcast.ml.train_nowcast import check_disjoint_splits

    check_disjoint_splits({"train": ["2025-08-01", "2025-08-01"], "val": ["2025-08-02", "2025-08-02"]})
    with pytest.raises(ValueError, match="overlap"):
        check_disjoint_splits({"train": ["2025-08-01", "2025-08-02"], "val": ["2025-08-02", "2025-08-03"]})


def test_negative_batch_cap_is_rejected(tmp_path):
    from stormcast.ml import train_nowcast

    with pytest.raises(SystemExit):
        train_nowcast.main(["--max-train-batches", "-1"])
    path = tmp_path / "c.yaml"
    path.write_text("ml: {max_train_batches: -3}", encoding="utf-8")
    with pytest.raises(ValueError, match="max_train_batches"):
        load_config(path)


def test_fss_window_follows_the_grid_spacing(offline_config):
    from dataclasses import replace

    import numpy as np

    from stormcast.ml.train import evaluate

    class Model(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], 1, 16, 16)
            out[:, 0, 8, 4] = 35.0 / 70.0
            return out

    cfg = replace(
        offline_config,
        grid=replace(offline_config.grid, resolution_m=3000),
        ml=replace(offline_config.ml, thresholds_dbz=(35,), max_dbz=70.0),
    )
    obs = np.zeros((1, 16, 16), dtype="float32")
    obs[0, 8, 8] = 40.0
    batch = {"x": torch.zeros(1, 1, 16, 16), "dbz": torch.from_numpy(obs), "bt13": torch.zeros(1, 16, 16)}
    result = evaluate(Model(), [batch], cfg, torch.device("cpu"))
    assert result["model_fss@35_9km"] == 0.0  # events 4 cells apart; 9 km is a 3-cell window here


def test_train_requires_the_35_dbz_threshold(offline_config, monkeypatch, tmp_path):
    from dataclasses import replace

    from stormcast.ml import train

    cfg = replace(offline_config, ml=replace(offline_config.ml, thresholds_dbz=(20, 45)))
    monkeypatch.setattr(train, "load_config", lambda path: cfg)
    with pytest.raises(ValueError, match="35"):
        train.main([])


def test_compare_runs_failure_leaves_no_partial_output(tmp_path):
    from tests.test_compare_runs import compare, write_run

    run = write_run(tmp_path, "A", {"unet": {"+10min": {"csi@235K": 0.5}}})
    md = tmp_path / "result.md"
    first = compare(run, "--out-md", md, "--out-png", tmp_path / "absent" / "result.png")
    assert first.returncode == 2 and not md.exists()
    assert "does not exist" in first.stderr
    assert compare(run, "--out-md", md).returncode == 0


def test_showcase_rejects_sub_nanosecond_time(tmp_path):
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "stormcast.ml.showcase", "--config", "configs/default.yaml",
         "--run-dir", str(tmp_path), "--time", "2025-08-28T07:10:00.0000000001+07:00",
         "--out", str(tmp_path / "x.png")],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    assert result.returncode == 2 and "Invalid --time" in result.stderr


def test_quality_report_depends_on_every_catalog_it_reads():
    pytest.importorskip("dagster")
    from stormcast.orchestration import dagster_defs as d

    assert d.data_quality_report.dependency_keys == {
        d.himawari_raw.key, d.himawari_frames.key, d.radar_index.key, d.radar_frames.key, d.pairs.key
    }  # fmt: skip
