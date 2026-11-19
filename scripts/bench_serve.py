"""Measure CPU forecast latency using synthetic brightness temperatures and the default model."""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
import yaml
from fastapi.testclient import TestClient

from stormcast.build_dataset import TIME_CHUNK, TIME_ENCODING
from stormcast.config import Config, load_config
from stormcast.grid import axis_centers
from stormcast.ml.nowcast import FRAME_STEP
from stormcast.ml.unet import UNet
from stormcast.serve.app import create_app

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
NOTE = "random-initialised weights, latency only; no skill claim"
ENDPOINTS = ("/v1/forecast", "/v1/forecast.png")
WINDOWS = 3


def prepare_run(directory: Path, grid: int | None) -> tuple[Path, Config, list[str], str]:
    settings = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if grid is not None:
        settings["grid"]["size"] = grid
    config_path = directory / "config.yaml"
    store = directory / "sat.zarr"
    start = pd.Timestamp("2025-08-14")
    n_frames = settings["ml"]["input_steps"] + settings["ml"]["lead_steps"] + WINDOWS - 1
    times = pd.date_range(start, periods=n_frames, freq=FRAME_STEP)
    settings["ml"].update(sat_zarr_path=str(store), split={"train": [str(start.date()), str(times[-1].date())]})
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")

    config = load_config(config_path)
    ml = config.ml
    bands = list(config.himawari.bands)
    size = config.grid.size
    rng = np.random.default_rng(ml.seed)
    bt = rng.uniform(180, 310, size=(n_frames, len(bands), size, size)).astype(np.float32)
    x, y = axis_centers(config.grid)
    xr.Dataset(
        {"bt": (("time", "band", "y", "x"), bt, {"units": "K"})},
        coords={"time": times, "band": bands, "x": x, "y": y},
    ).to_zarr(store, encoding={"time": TIME_ENCODING, "bt": {"chunks": (TIME_CHUNK, *bt.shape[1:])}}, zarr_format=2)

    torch.manual_seed(ml.seed)
    model = UNet(len(bands) * ml.input_steps, ml.lead_steps, base=ml.base_channels, sigmoid_output=False)
    torch.save(model.state_dict(), directory / "best.pt")

    issue_times = [f"{stamp.isoformat()}Z" for stamp in times[ml.input_steps - 1 : n_frames - ml.lead_steps]]
    return config_path, config, issue_times, bt.dtype.name


def measure(client: TestClient, endpoint: str, issue_times: list[str], runs: int, warmup: int) -> dict:
    samples = []
    for i in range(warmup + runs):
        params = {"time": issue_times[i % len(issue_times)]}
        start = time.perf_counter()
        response = client.get(endpoint, params=params)
        elapsed_ms = (time.perf_counter() - start) * 1_000
        response.raise_for_status()
        if i >= warmup:
            samples.append(elapsed_ms)

    p50, p95 = np.percentile(samples, [50, 95])
    return {
        "samples_ms": samples,
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog=NOTE)
    parser.add_argument("--runs", type=int, default=20, help="measured requests per endpoint (default: 20)")
    parser.add_argument("--warmup", type=int, default=3, help="discarded requests per endpoint (default: 3)")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads (default: 1)")
    parser.add_argument("--grid", type=int, help="override the square grid size (positive multiple of 16)")
    parser.add_argument("--out", type=Path, required=True, help="path for the JSON report")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing report")
    args = parser.parse_args()

    if args.runs < 1 or args.warmup < 0 or args.threads < 1:
        parser.error("--runs and --threads must be positive and --warmup must be nonnegative")
    if args.grid is not None and (args.grid < 16 or args.grid % 16):
        parser.error("--grid must be a positive multiple of 16 for the U-Net")
    if not args.overwrite and (args.out.exists() or args.out.is_symlink()):
        parser.error(f"{args.out} already exists; use --overwrite to replace it")

    torch.set_num_threads(args.threads)
    with tempfile.TemporaryDirectory(prefix="stormcast-bench-") as tmp:
        directory = Path(tmp)
        config_path, config, issue_times, dtype = prepare_run(directory, args.grid)
        with TestClient(create_app(config_path, directory)) as client:
            endpoints = {path: measure(client, path, issue_times, args.runs, args.warmup) for path in ENDPOINTS}

    report = {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cpu": platform.processor() or None,
        "threads": torch.get_num_threads(),
        "runs": args.runs,
        "warmup": args.warmup,
        "config": {
            "grid_size": config.grid.size,
            "resolution_m": config.grid.resolution_m,
            "bands": list(config.himawari.bands),
            "target_band": config.ml.target_band,
            "bt_dtype": dtype,
            "input_steps": config.ml.input_steps,
            "lead_steps": config.ml.lead_steps,
            "base_channels": config.ml.base_channels,
            "seed": config.ml.seed,
        },
        "endpoints": endpoints,
        "note": NOTE,
    }
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    try:
        with args.out.open("w" if args.overwrite else "x", encoding="utf-8") as report_file:
            report_file.write(content)
    except FileExistsError:
        parser.error(f"{args.out} already exists; use --overwrite to replace it")


if __name__ == "__main__":
    main()
