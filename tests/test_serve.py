"""Exercise the serving API with a tiny local Zarr and an untrained checkpoint."""

import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
import zarr

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
uvicorn = pytest.importorskip("uvicorn")
torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from stormcast.ml.unet import UNet  # noqa: E402
from stormcast.serve.__main__ import main  # noqa: E402
from stormcast.serve.app import create_app  # noqa: E402

ISSUED = "2025-08-14T06:00"


@pytest.fixture(scope="module", autouse=True)
def torch_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def run(tmp_path):
    times = pd.date_range("2025-08-14T05:50", periods=6, freq="10min").delete(4)
    frames = np.full((len(times), 2, 16, 16), 280.0, dtype=np.float32)
    frames[:, 0] += np.arange(len(times))[:, None, None]
    frames[:, 0, :8] += 8
    frames[0, 1] = 242.125
    frames[1, 1, :4] = 215.0
    frames[1, 1, 4:8] = 235.0
    frames[1, 1, 8, 0] = np.nan
    store = tmp_path / "sat.zarr"
    xr.Dataset(
        {"bt": (("time", "band", "y", "x"), frames)},
        coords={"time": times, "band": ["B08", "B13"]},
    ).to_zarr(store, zarr_format=2)

    config = tmp_path / "serve.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "himawari": {"bands": ["B08", "B13"]},
                "ml": {
                    "sat_zarr_path": str(store),
                    "input_steps": 2,
                    "lead_steps": 2,
                    "base_channels": 2,
                    "preload": True,
                    "bt_thresholds_k": [235, 215],
                    "split": {"train": ["2025-08-14", "2025-08-14"]},
                },
            }
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = UNet(4, 2, base=2, sigmoid_output=False).eval()
    torch.save(model.state_dict(), run_dir / "best.pt")
    (run_dir / "metrics.json").write_text(
        json.dumps({"band_mean": [270, 250], "band_std": [10, 20], "seed": 13, "git_commit": "abc123"}),
        encoding="utf-8",
    )
    # Expected forecast from the checkpoint and the two known inputs, in Kelvin.
    inputs = frames[:2].astype("float16").astype("float32")
    inputs[:, 0] = (inputs[:, 0] - 270) / 10
    inputs[:, 1] = (inputs[:, 1] - 250) / 20
    inputs[np.isnan(inputs)] = 0
    with torch.inference_mode():
        change = model(torch.from_numpy(inputs.reshape(1, 4, 16, 16)))[0].numpy()
    expected = (inputs[-1, 1] + change) * 20 + 250
    return config, run_dir, store, expected


@pytest.fixture
def client(run):
    config, run_dir, _, _ = run
    with TestClient(create_app(config, run_dir)) as test_client:
        yield test_client


def test_healthz(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_run_info(client):
    response = client.get("/v1/runs/info")
    assert response.status_code == 200
    assert response.json() == {
        "input_steps": 2,
        "lead_steps": 2,
        "bands": ["B08", "B13"],
        "seed": 13,
        "git_commit": "abc123",
        "bt_thresholds_k": [235, 215],
    }


def test_optional_run_metadata_and_recomputed_stats(run):
    config, run_dir, _, _ = run
    (run_dir / "metrics.json").unlink()
    with TestClient(create_app(config, run_dir)) as client:
        info = client.get("/v1/runs/info").json()
        assert info["seed"] is None
        assert info["git_commit"] is None
        assert client.get("/v1/forecast", params={"time": ISSUED}).status_code == 200


def test_forecast_uses_checkpoint_and_last_input(client, run):
    response = client.get("/v1/forecast", params={"time": "2025-08-14T13:00+07:00"})
    assert response.status_code == 200
    forecast = response.json()
    assert set(forecast) == {"issued_at", "leads"}
    assert forecast["issued_at"] == "2025-08-14T06:00:00Z"
    assert [lead["lead_minutes"] for lead in forecast["leads"]] == [10, 20]
    for lead, field in zip(forecast["leads"], run[3], strict=True):
        assert set(lead) == {"lead_minutes", "cold_fraction", "min_bt_k", "persistence"}
        assert lead["min_bt_k"] == pytest.approx(float(field.min()))
        assert lead["cold_fraction"] == {"235": float((field <= 235).mean()), "215": float((field <= 215).mean())}
        assert lead["persistence"] == {"cold_fraction": {"235": 0.5, "215": 0.25}, "min_bt_k": 215.0}
        for stats in (lead, lead["persistence"]):
            assert all(0 <= value <= 1 for value in stats["cold_fraction"].values())


def test_forecast_accepts_constant_target_band(run):
    config, run_dir, store, _ = run
    zarr.open_group(store, mode="r+")["bt"][:, 1] = 230.0
    metrics = {"band_mean": [270, 230], "band_std": [10, 0.0]}
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    with TestClient(create_app(config, run_dir)) as client:
        response = client.get("/v1/forecast", params={"time": ISSUED})

    assert response.status_code == 200
    leads = response.json()["leads"]
    assert len(leads) == 2
    for lead in leads:
        assert lead["min_bt_k"] == 230.0
        assert lead["cold_fraction"]["235"] == 1.0


@pytest.mark.parametrize(
    ("time", "reason"),
    [
        ("invalid", "timestamp"),
        ("2025-08-14T06:00:00.000000001Z", "not found"),
        ("2025-08-14T06:01", "not found"),
        ("2025-08-14T05:50", "input"),
        ("2025-08-14T06:10", "lead"),
    ],
)
def test_forecast_rejects_invalid_windows(client, time, reason):
    response = client.get("/v1/forecast", params={"time": time})
    assert response.status_code == 422
    assert reason in response.json()["detail"]


def test_forecast_png(client):
    response = client.get("/v1/forecast.png", params={"time": ISSUED})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    with Image.open(BytesIO(response.content)) as png:
        assert png.format == "PNG"
        assert 0 < png.width <= 1600 and 0 < png.height <= 600
        png.verify()
    assert client.get("/v1/forecast.png", params={"time": "2025-08-14T06:01"}).status_code == 422


@pytest.mark.parametrize("missing", ["config", "best.pt", "Zarr"])
def test_missing_artifact_fails_at_startup(run, missing):
    config, run_dir, store, _ = run
    if missing == "config":
        config = config.with_name("missing.yaml")
    elif missing == "best.pt":
        run_dir = run_dir.with_name("missing-run")
    else:
        store.rename(store.with_name("unused.zarr"))

    app = create_app(config, run_dir)
    with pytest.raises(FileNotFoundError, match=missing), TestClient(app):
        pytest.fail("Startup accepted a missing artifact")


def test_cli_defaults_to_loopback(run, monkeypatch):
    calls = []

    def check_server(app, *, host, port):
        calls.append((host, port))
        with TestClient(app) as client:
            assert client.get("/healthz").status_code == 200

    config, run_dir, _, _ = run
    monkeypatch.setattr(uvicorn, "run", check_server)
    main(["--config", str(config), "--run-dir", str(run_dir)])

    assert calls == [("127.0.0.1", 8100)]


def test_forecast_rejects_sub_nanosecond_offsets(client):
    assert client.get("/v1/forecast", params={"time": ISSUED + ":00Z"}).status_code == 200
    for time in (ISSUED + ":00.0000000001Z", ISSUED + ":00.000000000100Z"):
        response = client.get("/v1/forecast", params={"time": time})
        assert response.status_code == 422, time
