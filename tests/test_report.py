from dataclasses import replace
from pathlib import Path

import pandas as pd

from stormcast import catalog, pipeline
from stormcast.report import build_report


def test_report_handles_empty_catalog(offline_config):
    path = build_report(offline_config)

    assert path == Path(offline_config.paths.reports) / "data_quality.md"
    markdown = path.read_text(encoding="utf-8")
    assert markdown.startswith("# Data quality report (2025-08-01 to 2025-08-03)\n")
    assert "## Himawari-9\n_no data_" in markdown
    assert "## Radar Nha Be\n_no data_" in markdown
    assert "## Paired dataset\n_no pairs yet_" in markdown


def test_report_aggregates_catalog_in_configured_period(offline_config):
    cfg = replace(offline_config, period=replace(offline_config.period, end="2025-08-01"))
    nominal = pd.date_range("2025-08-01", periods=4, freq="10min")
    tables = {
        pipeline.T_HIMAWARI_RAW: {"size_bytes": [1_000_000_000, 500_000_000], "segment": [5, 4]},
        pipeline.T_HIMAWARI_FRAMES: {
            "nominal_time": nominal,
            "obs_time": nominal + pd.to_timedelta([2, 4, 9, 9], unit="min"),
            "status": ["ok", "ok", "bad", None],
        },
        pipeline.T_RADAR_INDEX: {"time_source": ["header", "header", "filename"]},
        pipeline.T_RADAR_FRAMES: {
            "scan_time": pd.to_datetime(["2025-08-01 00:00", "2025-08-01 00:15", "2025-08-01 00:30"]),
            "status": ["ok", "bad", "ok"],
        },
        pipeline.T_PAIRS: {"dt_seconds": [-120.0, 240.0]},
    }
    for table, rows in tables.items():
        catalog.write_partition(pd.DataFrame(rows), cfg.paths.catalog, table, "2025-08-01")
    catalog.write_partition(pd.DataFrame({"dt_seconds": [600.0]}), cfg.paths.catalog, pipeline.T_PAIRS, "2025-08-02")

    markdown = build_report(cfg).read_text(encoding="utf-8")

    assert "Raw files: 2 (1.50 GB downloaded, segments [4, 5] only)" in markdown
    assert "| ok | 2 | 50.0% |" in markdown
    assert "| bad | 1 | 25.0% |" in markdown
    assert "| unknown | 1 | 25.0% |" in markdown
    assert "Missing 10-min timesteps: 140" in markdown
    assert "Observation time minus nominal time: median 3.0 min" in markdown
    assert "Volumes indexed: 3 (time source: {'header': 2, 'filename': 1})" in markdown
    assert "Gaps longer than 20 min: 1 (longest 30 min)" in markdown
    assert "Pairs: 2" in markdown
    assert "|radar - satellite| time difference: median 3.0 min, max 4.0 min" in markdown
