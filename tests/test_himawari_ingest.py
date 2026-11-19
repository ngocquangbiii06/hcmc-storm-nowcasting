from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import boto3
import pandas as pd
import pytest

from stormcast.config import Config, HimawariConfig
from stormcast.ingest import himawari


@pytest.mark.parametrize(("configured", "expected"), [("auto", [4, 5]), (("5", 4), [5, 4])])
def test_wanted_segments_uses_hcmc_grid_or_explicit_override(configured, expected):
    cfg = Config(himawari=HimawariConfig(segments=configured))

    assert himawari.wanted_segments(cfg) == expected


def test_list_day_filters_paginated_objects(offline_config, monkeypatch):
    cfg = replace(offline_config, himawari=replace(offline_config.himawari, segments=(4, 5)))
    day = date(2025, 8, 2)
    prefix = f"{cfg.himawari.product}/2025/08/02/"
    key_b13 = prefix + "0000/HS_H09_20250802_0000_B13_FLDK_R20_S0410.DAT.bz2"
    key_b08 = prefix + "0010/HS_H09_20250802_0010_B08_FLDK_R20_S0510.DAT.bz2"
    client = Mock()
    paginator = client.get_paginator.return_value
    paginator.paginate.return_value = [
        {
            "Contents": [
                {"Key": key_b13, "Size": 123},
                {"Key": key_b13.replace("B13", "B14"), "Size": 10},
                {"Key": key_b13.replace("R20", "R10"), "Size": 10},
                {"Key": key_b13.replace("S0410", "S0310"), "Size": 10},
                {"Key": prefix + "README.txt", "Size": 10},
            ]
        },
        {},
        {"Contents": [{"Key": key_b08, "Size": 456}]},
    ]
    make_client = Mock(return_value=client)
    monkeypatch.setattr(boto3, "client", make_client)

    listing = himawari.list_day(cfg, day)

    make_client.assert_called_once()
    assert make_client.call_args.args == ("s3",)
    client.get_paginator.assert_called_once_with("list_objects_v2")
    paginator.paginate.assert_called_once_with(Bucket=cfg.himawari.bucket, Prefix=prefix)
    assert listing.to_dict("records") == [
        {
            "key": key_b13,
            "nominal_time": pd.Timestamp("2025-08-02 00:00"),
            "band": "B13",
            "segment": 4,
            "size_bytes": 123,
        },
        {
            "key": key_b08,
            "nominal_time": pd.Timestamp("2025-08-02 00:10"),
            "band": "B08",
            "segment": 5,
            "size_bytes": 456,
        },
    ]


def test_download_day_reuses_cached_file_and_cleans_partial_failure(offline_config, monkeypatch):
    cfg = offline_config
    day = date(2025, 8, 2)
    folder = "2025/08/02/0000"
    raw_dir = cfg.paths.bronze / "himawari" / folder
    raw_dir.mkdir(parents=True)
    (raw_dir / "cached.dat").write_bytes(b"old")
    keys = [f"{cfg.himawari.product}/{folder}/{name}.dat" for name in ("cached", "fresh", "failed")]
    listing = pd.DataFrame({"key": keys, "size_bytes": [3, 3, 3]})
    client = Mock()

    def download_file(bucket, key, filename):
        assert bucket == cfg.himawari.bucket
        name = key.rsplit("/", 1)[-1]
        assert Path(filename).parent == raw_dir
        assert Path(filename).name.startswith(f"{name}.") and Path(filename).suffix == ".part"
        Path(filename).write_bytes(b"new")
        if key == keys[2]:
            raise OSError("offline fixture failure")

    client.download_file.side_effect = download_file
    monkeypatch.setattr(boto3, "client", Mock(return_value=client))
    monkeypatch.setattr(himawari, "list_day", Mock(return_value=listing))

    result = himawari.download_day(cfg, day)

    assert result["status"].tolist() == ["cached", "downloaded", "error: offline fixture failure"]
    assert result["local_path"].tolist() == [
        f"bronze/himawari/{folder}/{name}.dat" for name in ("cached", "fresh", "failed")
    ]
    assert [download.args[1] for download in client.download_file.call_args_list] == keys[1:]
    assert (raw_dir / "cached.dat").read_bytes() == b"old"
    assert (raw_dir / "fresh.dat").read_bytes() == b"new"
    assert not (raw_dir / "failed.dat").exists()
    assert not list(raw_dir.glob("*.part"))
