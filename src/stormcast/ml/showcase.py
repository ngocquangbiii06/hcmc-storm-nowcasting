"""Render one test window of satellite nowcasts from a local training run.

The run's metrics.json supplies the per-band mean and standard deviation. If
they are absent, recompute them with band_stats on the training window indices
using the training config's seed and the original Zarr (max_frames=300).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from matplotlib.animation import PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from stormcast.config import MLConfig, load_config
from stormcast.ml.baselines import optical_flow_forecast, persistence
from stormcast.ml.metrics import Contingency
from stormcast.ml.nowcast import FRAME_STEP, SatNowcastDataset, resolve_band_stats, window_indices
from stormcast.ml.train_nowcast import forward
from stormcast.ml.unet import UNet

COLD_K = 235.0


def _band_stats(ds: xr.Dataset, cfg: MLConfig, run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    path = run_dir / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if "bands" in metrics:
        bands = [str(band) for band in ds["band"].values]
        if bands != metrics["bands"]:
            raise ValueError(f"Zarr bands do not match the run: {bands} (saved: {metrics['bands']})")
    return resolve_band_stats(ds, cfg, metrics)


def _render(out: Path, t0: pd.Timestamp, fields: dict[str, np.ndarray], valid: np.ndarray) -> None:
    observed = next(iter(fields.values()))
    lead_steps = len(observed)
    animated = out.suffix.lower() == ".gif"
    columns = 1 if animated else lead_steps
    fig = Figure(figsize=(2.15 * columns + 2.5, 9.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(fields), columns, squeeze=False)
    # Match the brightness-temperature range used to estimate optical flow.
    scale = ScalarMappable(norm=Normalize(180, 310), cmap="viridis")
    fig.colorbar(scale, ax=axes.ravel().tolist(), label="Brightness temperature (K)", shrink=0.85, extend="both")
    title_break = "\n" if animated else " | "
    fig.suptitle(f"Issued {t0:%Y-%m-%d %H:%M} UTC{title_break}White contours at {COLD_K:g} K")

    def draw_lead(lead: int, column: int) -> None:
        for row, (name, frames) in enumerate(fields.items()):
            ax = axes[row, column]
            ax.clear()
            frame = np.ma.masked_invalid(frames[lead])
            ax.imshow(frame, cmap=scale.cmap, norm=scale.norm, interpolation="nearest")
            if frame.count() and frame.min() <= COLD_K < frame.max():
                ax.contour(frame, levels=[COLD_K], colors="white", linewidths=0.8)
            ax.set(xticks=[], yticks=[])
            if column == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center")
            if row == 0:
                minutes = (lead + 1) * (FRAME_STEP // pd.Timedelta(minutes=1))
                ax.set_title(f"+{minutes} min")
            else:
                table = Contingency()
                pred = frames[lead]
                table.update_events(pred <= COLD_K, observed[lead] <= COLD_K, valid[lead] & np.isfinite(pred))
                score = f"{table.csi:.3f}" if np.isfinite(table.csi) else "N/A"
                ax.set_title(f"CSI@{COLD_K:g}K = {score}", fontsize=9)

    if animated:
        writer = PillowWriter(fps=2)
        with writer.saving(fig, out, dpi=120):
            for lead in range(lead_steps):
                draw_lead(lead, 0)
                writer.grab_frame()
    else:
        for lead in range(lead_steps):
            draw_lead(lead, lead)
        fig.savefig(out, format="png", dpi=120)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render one test window of satellite nowcasts.")
    parser.add_argument("--config", type=Path, required=True, help="training config YAML")
    parser.add_argument("--run-dir", type=Path, required=True, help="run directory containing best.pt")
    parser.add_argument("--time", required=True, help="nominal UTC time of the last input frame")
    parser.add_argument("--out", type=Path, required=True, help="output .png or .gif")
    args = parser.parse_args(argv)
    if args.out.suffix.lower() not in {".png", ".gif"}:
        parser.error("--out must end in .png or .gif")
    try:
        if re.search(r"[.,]\d{10,}", args.time):
            raise ValueError("sub-nanosecond precision")
        t0 = pd.Timestamp(args.time)
    except ValueError:
        parser.error(f"Invalid --time {args.time!r}. Use a UTC timestamp such as '2025-08-28 08:00'.")
    if t0.tzinfo is not None:
        t0 = t0.tz_convert("UTC").tz_localize(None)

    cfg = load_config(args.config)
    m = cfg.ml
    if m.input_steps < 2:
        parser.error("input_steps must be >= 2 for optical flow")
    zarr_path = str(Path(m.sat_zarr_path).resolve())
    with xr.open_zarr(zarr_path) as ds:
        times = ds["time"].values
        test = window_indices(times, *m.split["test"], m.input_steps, m.lead_steps)
        selected = test[pd.DatetimeIndex(times[test]) == t0]
        if not selected.size:
            parser.error(f"No valid test window for {args.time!r}. The full window must be present in the test split.")
        try:
            mean, std = _band_stats(ds, m, args.run_dir)
        except ValueError as exc:
            parser.error(str(exc))

    data = SatNowcastDataset(zarr_path, selected[:1], mean, std, m.input_steps, m.lead_steps, m.target_band)
    with data.ds as ds:
        if m.preload:
            # Match the training preload precision before reading just the selected window.
            ds["bt"] = ds["bt"].astype("float16")
        sample = data[0]

    device = torch.device("cpu")
    model = UNet(len(cfg.himawari.bands) * m.input_steps, m.lead_steps, base=m.base_channels, sigmoid_output=False)
    model.load_state_dict(torch.load(args.run_dir / "best.pt", map_location=device, weights_only=True))
    model.eval()
    batch = {key: sample[key].unsqueeze(0) for key in ("x", "last_norm")}
    with torch.no_grad():
        unet = forward(model, batch, device)[0].numpy() * float(std[data.band]) + float(mean[data.band])

    last, prev = sample["last"].numpy(), sample["prev"].numpy()
    fields = {
        f"Observed {m.target_band}": sample["target"].numpy(),
        "U-Net": unet,
        "Optical flow": optical_flow_forecast(prev, last, m.lead_steps),
        "Persistence": persistence(last, m.lead_steps),
    }
    _render(args.out, t0, fields, sample["valid"].numpy())


if __name__ == "__main__":
    main()
