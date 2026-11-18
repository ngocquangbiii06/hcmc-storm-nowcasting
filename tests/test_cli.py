from datetime import date
from unittest.mock import Mock, call

import pytest

from stormcast import cli, pipeline, report
from stormcast.ingest import himawari


def test_daily_step_runs_each_day_inclusive(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text('period: {start: "2025-08-01", end: "2025-08-05"}\n', encoding="utf-8")
    run_day = Mock()
    monkeypatch.setitem(cli.DAILY_STEPS, "run-day", run_day)

    assert cli.main(["--config", str(config), "run-day", "--start", "2025-08-02", "--end", "2025-08-04"]) == 0

    cfg = cli.load_config(config)
    assert run_day.call_args_list == [call(cfg, date(2025, 8, day)) for day in (2, 3, 4)]


def test_daily_step_uses_config_period_by_default(offline_config, monkeypatch):
    align = Mock()
    load = Mock(return_value=offline_config)
    monkeypatch.setattr(cli, "load_config", load)
    monkeypatch.setitem(cli.DAILY_STEPS, "align", align)

    assert cli.main(["align"]) == 0

    load.assert_called_once_with("configs/default.yaml")
    assert align.call_args_list == [call(offline_config, date(2025, 8, day)) for day in (1, 2, 3)]


def test_radar_index_forwards_archive(offline_config, tmp_path, monkeypatch):
    index = Mock()
    monkeypatch.setattr(cli, "load_config", Mock(return_value=offline_config))
    monkeypatch.setattr(pipeline, "radar_index", index)
    archive = str(tmp_path / "volumes.zip")

    assert cli.main(["radar-index", "--archive", archive]) == 0

    index.assert_called_once_with(offline_config, archive)


@pytest.mark.parametrize(
    ("command", "module", "function", "result"),
    [
        ("build", pipeline, "build", "paired.zarr"),
        ("build-sat", pipeline, "build_sat", "satellite.zarr"),
        ("report", report, "build_report", "data_quality.md"),
        ("segments", himawari, "wanted_segments", [4, 5]),
    ],
)
def test_command_prints_result(command, module, function, result, offline_config, tmp_path, monkeypatch, capsys):
    result = tmp_path / result if isinstance(result, str) else result
    step = Mock(return_value=result)
    monkeypatch.setattr(cli, "load_config", Mock(return_value=offline_config))
    monkeypatch.setattr(module, function, step)

    assert cli.main([command]) == 0

    step.assert_called_once_with(offline_config)
    assert capsys.readouterr().out == f"{result}\n"
