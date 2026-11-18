import pytest

from stormcast.config import (
    Config,
    GridConfig,
    HimawariConfig,
    PathsConfig,
    PeriodConfig,
    ProcessingConfig,
    RadarConfig,
)


@pytest.fixture
def offline_config(tmp_path):
    return Config(
        period=PeriodConfig(start="2025-08-01", end="2025-08-03"),
        grid=GridConfig(size=2),
        paths=PathsConfig(data_root=str(tmp_path / "data"), reports=str(tmp_path / "reports")),
        himawari=HimawariConfig(bands=("B13", "B08"), segments=(4,), download_workers=1),
        radar=RadarConfig(raw_dir=str(tmp_path / "radar")),
        processing=ProcessingConfig(workers=1),
    )
