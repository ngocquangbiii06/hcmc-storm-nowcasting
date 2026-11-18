from datetime import date
from unittest.mock import Mock

import pandas as pd
import pytest

dagster = pytest.importorskip("dagster")

from stormcast.orchestration import dagster_defs  # noqa: E402


def test_daily_asset_dependencies_and_partition_keys():
    assert dagster_defs.daily.get_partition_keys() == [f"2025-08-{day:02d}" for day in range(1, 32)]
    assert dagster_defs.himawari_frames.dependency_keys == {dagster_defs.himawari_raw.key}
    assert dagster_defs.radar_frames.dependency_keys == {dagster_defs.radar_index.key}
    assert dagster_defs.pairs.dependency_keys == {dagster_defs.himawari_frames.key, dagster_defs.radar_frames.key}
    assert dagster_defs.gold_zarr.dependency_keys == {dagster_defs.pairs.key}
    assert dagster_defs.gold_sat_zarr.dependency_keys == {dagster_defs.himawari_frames.key}


def test_partitioned_asset_calls_pipeline_and_reports_status(offline_config, monkeypatch):
    load = Mock(return_value=offline_config)
    download = Mock(return_value=pd.DataFrame({"status": ["cached", "downloaded", "cached"]}))
    monkeypatch.setattr(dagster_defs, "load_config", load)
    monkeypatch.setattr(dagster_defs.pipeline, "himawari_download", download)

    with dagster.build_asset_context(partition_key="2025-08-02") as context:
        result = dagster_defs.himawari_raw(context)

    load.assert_called_once_with(dagster_defs.CONFIG_PATH)
    download.assert_called_once_with(offline_config, date(2025, 8, 2))
    assert result.metadata["rows"] == 3
    assert result.metadata["status_counts"].value == {"cached": 2, "downloaded": 1}


def test_unpartitioned_asset_reports_gold_path(offline_config, monkeypatch):
    output = offline_config.paths.gold / "satellite.zarr"
    build = Mock(return_value=output)
    monkeypatch.setattr(dagster_defs, "load_config", Mock(return_value=offline_config))
    monkeypatch.setattr(dagster_defs.pipeline, "build_sat", build)

    result = dagster_defs.gold_sat_zarr()

    build.assert_called_once_with(offline_config)
    assert result.metadata["path"] == str(output)
