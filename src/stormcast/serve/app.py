"""Serve U-Net forecasts and the persistence baseline from a local Zarr store."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from stormcast.config import MLConfig, load_config
from stormcast.ml.nowcast import FRAME_STEP, normalize_inputs, resolve_band_stats
from stormcast.ml.train_nowcast import forward
from stormcast.ml.unet import UNet

DEVICE = torch.device("cpu")
LEAD_MINUTES = FRAME_STEP // pd.Timedelta(minutes=1)


@dataclass
class _ForecastRun:
    bt: xr.DataArray
    positions: dict[pd.Timestamp, int]
    model: UNet
    cfg: MLConfig
    mean: np.ndarray
    std: np.ndarray
    band: int
    info: dict

    @torch.inference_mode()
    def predict(self, time: str) -> tuple[pd.Timestamp, np.ndarray, np.ndarray]:
        try:
            if re.search(r"[.,]\d{10,}", time):
                raise ValueError("sub-nanosecond precision")
            issued_at = pd.to_datetime(time, format="ISO8601", utc=True)
            if pd.isna(issued_at):
                raise ValueError("empty timestamp")
        except ValueError as exc:
            raise HTTPException(422, "Use an ISO 8601 timestamp such as 2025-08-14T06:00Z.") from exc

        t0 = issued_at.tz_localize(None)
        if t0 not in self.positions:
            raise HTTPException(422, "Issue time not found in Zarr. Use an exact nominal UTC frame time.")
        input_times = [t0 + offset * FRAME_STEP for offset in range(1 - self.cfg.input_steps, 1)]
        lead_times = [t0 + offset * FRAME_STEP for offset in range(1, self.cfg.lead_steps + 1)]
        for part, times in (("input", input_times), ("lead", lead_times)):
            for frame in times:
                if frame not in self.positions:
                    raise HTTPException(422, f"Forecast window is missing {part} frame {frame.isoformat()}Z in Zarr.")

        raw = self.bt.isel(time=[self.positions[frame] for frame in input_times]).values
        if self.cfg.preload:
            raw = raw.astype("float16")
        inputs = raw.astype("float32")
        with np.errstate(divide="ignore", invalid="ignore"):
            sample = normalize_inputs(inputs, self.mean, self.std, self.band)
        batch = {key: value.unsqueeze(0) for key, value in sample.items()}
        predicted = forward(self.model, batch, DEVICE)[0].numpy()
        predicted = predicted * float(self.std[self.band, 0, 0]) + float(self.mean[self.band, 0, 0])
        return issued_at, predicted, inputs[-1, self.band]


def _recorded_seed(path: Path) -> int | None:
    if not path.is_file():
        return None
    settings = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return (settings.get("ml") or {}).get("seed")


def _summarize(field: np.ndarray, thresholds: tuple[float, ...]) -> dict:
    finite = field[np.isfinite(field)]
    return {
        "cold_fraction": {
            str(float(threshold)).removesuffix(".0"): np.count_nonzero(finite <= threshold) / field.size
            for threshold in thresholds
        },
        "min_bt_k": float(finite.min()) if finite.size else None,
    }


def _render_png(issued_at: pd.Timestamp, predicted: np.ndarray, last: np.ndarray, band: str) -> bytes:
    leads = len(predicted)
    fig = Figure(figsize=(min(2 * leads + 1, 14), 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, leads, squeeze=False)
    fig.suptitle(f"{band} issued {issued_at:%Y-%m-%d %H:%M} UTC")
    axes[0, 0].set_ylabel("U-Net")
    axes[1, 0].set_ylabel("Persistence")
    for i, frame in enumerate(predicted):
        axes[0, i].set_title(f"+{(i + 1) * LEAD_MINUTES} min")
        for ax, field in zip(axes[:, i], (frame, last), strict=True):
            image = ax.imshow(field, cmap="viridis", vmin=180, vmax=310, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Brightness temperature (K)")
    output = BytesIO()
    fig.savefig(output, format="png", dpi=100)
    return output.getvalue()


def create_app(config_path: str | Path, run_dir: str | Path) -> FastAPI:
    """Create the API, deferring config, Zarr and checkpoint I/O to startup."""
    config_path, run_dir = Path(config_path), Path(run_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not config_path.is_file():
            raise FileNotFoundError(f"Training config not found: {config_path}")
        config = load_config(config_path)
        cfg = config.ml
        checkpoint = run_dir / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Run checkpoint best.pt not found: {checkpoint}")
        store = Path(cfg.sat_zarr_path).resolve()
        if not store.is_dir():
            raise FileNotFoundError(f"Satellite Zarr store not found: {store}")
        if cfg.input_steps < 1 or cfg.lead_steps < 1:
            raise ValueError("Forecast config requires positive input_steps and lead_steps")

        metrics_path = run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
        seed = metrics.get("seed")
        if seed is None:
            seed = _recorded_seed(run_dir / "config.yaml")
        if seed is None and config_path != run_dir / "config.yaml":
            seed = _recorded_seed(config_path)

        with xr.open_zarr(store) as ds:
            bt = ds["bt"]
            if bt.dims != ("time", "band", "y", "x"):
                raise ValueError(f"Expected Zarr brightness-temperature dimensions (time, band, y, x): {store}")
            bands = [str(band) for band in ds["band"].values]
            if len(bands) != len(config.himawari.bands) or bands != metrics.get("bands", bands):
                raise ValueError(f"Zarr bands do not match the run: {bands}")
            if cfg.target_band not in bands:
                raise ValueError(f"Target band {cfg.target_band!r} not found in Zarr: {store}")
            band = bands.index(cfg.target_band)
            times = pd.DatetimeIndex(ds["time"].values)
            if times.empty or not times.is_unique or times.hasnans:
                raise ValueError(f"Expected nonempty, unique frame times in Zarr: {store}")
            positions = {frame: i for i, frame in enumerate(times)}

            if ("band_mean" not in metrics or "band_std" not in metrics) and "train" not in cfg.split:
                raise ValueError("Run needs saved band statistics or ml.split.train in the config to recompute them")
            stats_cfg = replace(cfg, seed=seed) if seed is not None else cfg
            raw_mean, raw_std = resolve_band_stats(ds, stats_cfg, metrics)
            raw_std = raw_std.astype("float64", copy=False)
            mean, std = raw_mean.astype("float32"), raw_std.astype("float32")
            if mean.shape != (len(bands),) or std.shape != mean.shape:
                raise ValueError("Expected one band mean and standard deviation per Zarr band")
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(raw_std < 0):
                raise ValueError("Band statistics require finite means and nonnegative finite standard deviations")

            model = UNet(len(bands) * cfg.input_steps, cfg.lead_steps, base=cfg.base_channels, sigmoid_output=False)
            model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
            model.eval()
            info = {
                "input_steps": cfg.input_steps,
                "lead_steps": cfg.lead_steps,
                "bands": bands,
                "seed": seed,
                "git_commit": metrics.get("git_commit"),
                "bt_thresholds_k": cfg.bt_thresholds_k,
            }
            yield {"run": _ForecastRun(bt, positions, model, cfg, mean[:, None, None], std[:, None, None], band, info)}

    app = FastAPI(title="HCMC Storm Nowcasting", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/v1/runs/info")
    def run_info(request: Request) -> dict:
        return request.state.run.info

    @app.get("/v1/forecast")
    def forecast(request: Request, time: str) -> dict:
        run = request.state.run
        issued_at, predicted, last = run.predict(time)
        thresholds = run.cfg.bt_thresholds_k
        persistence = _summarize(last, thresholds)
        return {
            "issued_at": issued_at.isoformat().replace("+00:00", "Z"),
            "leads": [
                {"lead_minutes": i * LEAD_MINUTES, **_summarize(field, thresholds), "persistence": persistence}
                for i, field in enumerate(predicted, start=1)
            ],
        }

    @app.get("/v1/forecast.png", responses={200: {"content": {"image/png": {}}}}, response_class=Response)
    def forecast_png(request: Request, time: str) -> Response:
        run = request.state.run
        issued_at, predicted, last = run.predict(time)
        return Response(_render_png(issued_at, predicted, last, run.cfg.target_band), media_type="image/png")

    return app
