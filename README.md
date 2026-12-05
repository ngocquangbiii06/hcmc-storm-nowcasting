<div align="center">

# HCMC Storm Nowcasting

**An end-to-end pipeline and U-Net that forecasts the next 60 minutes of cloud-top temperature over Ho Chi Minh City from raw Himawari-9 satellite data.**

Raw geostationary satellite files go in; a quality-checked, analysis-ready dataset and a short-term storm-cloud forecast come out, scored against simple baselines on days the model never saw.

**Python · PyTorch · SatPy · xarray · Zarr · Dagster · Docker**

[See it](#see-it-in-action) · [Design](#system-design) · [Results](#results) · [Limitations](#limitations) · [Run it](#quickstart)

</div>

## From raw satellite files to a 60-minute storm-cloud forecast

Afternoon thunderstorms over Ho Chi Minh City form and move within an hour, and a full-disk Himawari-9 scan is hundreds of gigabytes a month of files in a format few tools read directly. Turning that into something a model can learn from needs careful navigation, calibration, time alignment and quality control.

The pipeline pulls only the segments that cover southern Vietnam from the NOAA open-data bucket on AWS, calibrates them to brightness temperature, regrids them onto a 256x256 km grid centred on the Nha Be weather radar, checks every frame and publishes a chunked Zarr dataset. A U-Net then forecasts the next 60 minutes, and its skill at predicting cold (deep-convective) cloud is compared against persistence and optical-flow extrapolation on held-out days.

The pipeline also contains a radar branch (raw radar volumes to CAPPI with Py-ART, paired with the satellite frames), tested on synthetic volumes and ready for when radar data is available.

> Status: proof of concept on one rainy-season month. August 2025 fully processed (4,393 frames, 100% QC pass) and a U-Net trained and evaluated against two baselines on 5 held-out days; see [Results](#results).

## See it in action

<table>
  <tr><th>Himawari-9 B13 and B08 brightness temperature, 2025-08-01 08:00 UTC, over southern Vietnam</th></tr>
  <tr>
    <td><img src="reports/smoke_himawari_20250801_0800.png" width="720" alt="Two panels of regridded Himawari-9 data centred on the Nha Be radar (red cross): band 13 infrared window brightness temperature showing cloud structure and band 8 water-vapour brightness temperature, with the real observation time 08:03:52 UTC in the title" /></td>
  </tr>
</table>

<p align="center"><sub>Real output of the ingest and regrid steps for one timestep of public NOAA Himawari-9 data (a pipeline smoke test, not a forecast).
<a href="docs/assets/app/README.md">Provenance of this figure</a>.</sub></p>

## System design

```mermaid
flowchart LR
    subgraph Sources
        S3[(NOAA S3<br/>noaa-himawari9)]
        RAW[(Weather radar<br/>raw volumes, optional)]
    end
    subgraph Bronze
        HB[HSD segments 4-5<br/>B08, B13-B16]
        RB[Radar index]
    end
    subgraph Silver
        HS[Brightness temperature<br/>5 bands, 256x256]
        RS[CAPPI 2 km<br/>256x256]
    end
    subgraph Gold
        ZS[(Himawari Zarr)]
        ZP[(Radar + satellite<br/>pairs Zarr)]
    end
    S3 -->|boto3 + segment selection| HB -->|SatPy| HS --> ZS --> NC[U-Net nowcast<br/>+0 to +60 min]
    RAW --> RB -->|Py-ART| RS
    HS & RS --> ZP --> RT[U-Net<br/>satellite to radar]
    HS & RS -.-> C[(Parquet catalog<br/>+ QC report)]
```

Orchestrated as daily-partitioned **Dagster** assets; the same steps run from a plain CLI and from Kaggle/Colab notebooks (the heavy download runs next to the data, only the regridded output comes back).

Ingest, processing and modelling are separate layers (bronze, silver, gold): each step writes its own output and can be re-run independently, and the forecasting model reads only the gold Zarr.

## Engineering highlights

| Problem | Solution |
|---|---|
| A full-disk scan for 5 bands is ~550 GB/month | Compute the needed segments from the satellite's fixed-grid navigation equations, so only segments 4-5 are downloaded (**~110 GB/month, 80% less**); keep only regridded output (~1% of raw) |
| Slow residential link to us-east-1 (~30 KB/s per stream) | Ingest runs on Kaggle/Colab next to the data; raw files are deleted right after processing and only the regridded output is kept |
| A satellite file timestamp is not the observation time | The disk is scanned north to south; HCMC is observed **~4 min after** the nominal time (measured), so the real observation time is stored and used for alignment |
| Missing / corrupt files (e.g. 141/144 timesteps on 2025-08-01) | Frame-level QC (range, NaN fraction, flat fields, time gaps) in a Parquet catalog; forecast windows that span a gap are dropped |
| Train/test leakage in time series | Day-blocked splits, and each input+target window must lie entirely inside one split |
| Re-runs | Idempotent steps: cached downloads, skip-if-exists outputs, per-day catalog partitions, atomic writes, catalog paths relative to the data root (portable between Colab and local) |

## Results

### Data pipeline (August 2025, one Kaggle CPU run)

| Metric | Value |
|---|---|
| Raw Himawari files ingested | 43,930 files, **113.5 GB** (segments 4-5 only; ~550 GB for the full disk) |
| Frames passing QC | **4,393 / 4,393 (100%)** over 31 days |
| Timesteps missing upstream on S3 | 71 of 4,464 (recorded, never fatal) |
| Observation time minus file timestamp | **3.9 min** (median), used for alignment |
| Output kept | 3.1 GB silver NetCDF + 3.3 GB gold Zarr (~6% of raw) |
| Throughput | ~45 s download + ~10 min processing per day on 4 CPUs; 5.5 h for the month |

### Nowcasting skill (held-out days 27–31 Aug, 591 forecast windows)

CSI for cold cloud tops, higher is better (B13 ≤ 235 K: convective cloud, ≤ 220 K: deep convection):

| Method | +10 min | +30 min | +60 min | +60 min, ≤ 220 K | MAE +60 min (K) |
|---|---|---|---|---|---|
| Persistence | 0.839 | 0.678 | 0.539 | 0.420 | 12.4 |
| Optical flow (Farneback) | 0.873 | 0.713 | 0.557 | 0.442 | 12.0 |
| **U-Net** (4 input frames × 5 bands, residual) | **0.913** | **0.806** | **0.678** | **0.601** | **8.4** |

The U-Net beats optical flow at every lead time, and the margin grows with lead time (+0.12 CSI at +60 min,
+0.16 for deep convection): extrapolation can move clouds but not grow or decay them, which is what the
network learns. Trained 30 epochs on a Kaggle T4 (~82 s/epoch); one month of wet-season data, so treat the
numbers as a proof of concept.

Generate a Markdown CSI table for the README with the saved Kaggle run directories.
```bash
python -m stormcast.ml.compare_runs runs/A runs/B runs/C --out-md compare.md --out-png compare.png
```
The command uses the test split by default and requires `--overwrite` to replace existing outputs.

## Quickstart

Run commands from the repository root. For a fresh environment with package access, create and activate
the environment and install the project extras. If you already have a provisioned Windows `.venv`, skip
the installation and use the PowerShell commands in [Verified commands](#verified-commands).

```bash
mamba env create -f environment.yml && conda activate stormcast
pip install -e ".[dev,orchestration,ml]"
```

The test suite and segment selection can run offline in an installed environment.

```bash
pytest
stormcast segments                                                   # -> [4, 5]
```

The download step needs access to NOAA's S3 bucket. The subsequent steps use the downloaded files and
the satellite dataset built from them.

```bash
stormcast himawari-download --start 2025-08-01 --end 2025-08-01
stormcast himawari-process  --start 2025-08-01 --end 2025-08-01
stormcast build-sat && stormcast report
python -m stormcast.ml.train_nowcast
```

The Dagster UI requires both `dagster` and `dagster-webserver`, which are included in the `orchestration`
extra. You can validate the asset definitions offline with the Python command in [Verified commands](#verified-commands).

```bash
dagster dev -f src/stormcast/orchestration/dagster_defs.py           # UI with lineage + backfills
```

With the local satellite Zarr and a trained run, compare observed B13 with U-Net, optical flow, and persistence
for one test window. Use the training config and the nominal UTC time of the last input frame.
The CLI exports a PNG grid or, with `--out showcase.gif`, one GIF frame per lead time.

```bash
python -m stormcast.ml.showcase --config configs/default.yaml --run-dir runs/nowcast-YYYYMMDD-HHMMSS \
  --time "2025-08-28 08:00" --out showcase.png
```

On a slow connection, run next to the data instead:
- **Kaggle** (runs in the background): [notebooks/kaggle_himawari.ipynb](notebooks/kaggle_himawari.ipynb) (CPU, internet on) → add its output as input to [notebooks/kaggle_train_nowcast.ipynb](notebooks/kaggle_train_nowcast.ipynb) (GPU T4).
- **Colab**: `python scripts/package_for_colab.py`, upload `dist/stormcast-code.zip` to `MyDrive/stormcast/`, run [notebooks/colab_himawari.ipynb](notebooks/colab_himawari.ipynb) then [notebooks/colab_train_nowcast.ipynb](notebooks/colab_train_nowcast.ipynb).

Radar branch (when data is available): `stormcast radar-index --archive radar.zip`, `radar-process`, `align`, `build`, then `python -m stormcast.ml.train`.

All settings (grid, bands, tolerances, QC thresholds, splits, model) live in [configs/default.yaml](configs/default.yaml).

## Serve a forecast

Use the repository owner's trained nowcasting run directory (`best.pt` and, if available, `metrics.json`),
its matching training config, and the local satellite Zarr referenced by that config. Install the `ml` and
`serve` extras with `pip install -e ".[ml,serve]"`. The server listens on `127.0.0.1:8100` by default.

```bash
python -m stormcast.serve --config configs/default.yaml --run-dir runs/nowcast-YYYYMMDD-HHMMSS
curl "http://127.0.0.1:8100/v1/runs/info"
curl "http://127.0.0.1:8100/v1/forecast?time=2025-08-14T06:00"
curl "http://127.0.0.1:8100/v1/forecast.png?time=2025-08-14T06:00" -o forecast.png
```

`time` is the nominal UTC time of the last input frame. Every input and lead timestamp must exist in the Zarr.
The JSON includes minimum brightness temperature in Kelvin and the cold-pixel fraction of the full grid for
each configured threshold and lead, with the last input frame as the persistence baseline.

### Measure serving latency

Run the CPU benchmark from the repository root with the `ml` and `serve` extras installed.

```bash
python scripts/bench_serve.py --out serving-latency.json
```

The benchmark uses the default grid and U-Net configuration with synthetic brightness temperatures.
It records warmed, in-process request latency, including Zarr reads, inference, and JSON or PNG response
generation. The report includes individual timings and percentile summaries. Use `--threads` to set the
PyTorch thread count and `--overwrite` to replace an existing report.

`random-initialised weights, latency only; no skill claim`

Measured on one machine (Windows 11, Intel i7-12800H, CPU only, PyTorch 2.14, 256x256 grid, 5 bands, 4 input
and 6 lead steps, 20 measured requests after 3 warm-up requests per endpoint):

| Threads | `/v1/forecast` p50 / p95 | `/v1/forecast.png` p50 / p95 |
|---:|---:|---:|
| 1 | 1.5-1.6 s / 1.7 s | 2.6-2.8 s / 3.1-3.2 s |
| 4 | 0.48 s / 0.52 s | 1.4 s / 2.0 s |

The 1-thread row spans two repeated runs; the 4-thread row is a single run. Timings move with machine load,
so treat them as an order of magnitude. They measure inference and response generation only, with
random-initialised weights, so they say nothing about forecast quality.

## Repository layout

```
configs/default.yaml           pipeline + training configuration
src/stormcast/
  geos.py                      Himawari fixed-grid navigation -> which segments to download
  grid.py                      the shared 256x256 target grid
  ingest/                      S3 download (Himawari), archive index (radar)      [bronze]
  process/                     SatPy calibration + resampling, Py-ART CAPPI       [silver]
  align.py, build_dataset.py   time matching, Zarr writers                        [gold]
  quality.py, report.py        QC rules + markdown data-quality report
  catalog.py                   per-day Parquet catalog (query with DuckDB)
  pipeline.py, cli.py          steps + command line
  orchestration/dagster_defs.py
  ml/nowcast.py, train_nowcast.py   satellite nowcasting (U-Net vs persistence / optical flow)
  ml/dataset.py, train.py           satellite -> radar retrieval
  ml/metrics.py, baselines.py, unet.py
notebooks/                     Kaggle / Colab ingest (CPU) and training (GPU)
scripts/                       quick-look figures, Colab packaging
tests/                         unit + integration tests (incl. synthetic radar and a training smoke run)
```
[U-Net nowcasting model card](docs/MODEL_CARD.md)

## Data

- **Himawari-9 AHI L1b**: NOAA Open Data Dissemination, `s3://noaa-himawari9` (public, no credentials).
- Grid centre: Nha Be weather radar site (10.6596°N, 106.7283°E).

## Limitations

- Cloud-top temperature is a proxy for convection; there are no lightning or rain-gauge labels in this version.
- One month (August 2025, wet season) to start with; more months are a config change away.
- No parallax correction yet: tall storm tops appear displaced by a few km at this viewing angle.

## Tech stack

Python · SatPy / pyresample · Py-ART · xarray · Zarr · Dask · boto3 · Parquet / DuckDB · Dagster · Docker · GitHub Actions · PyTorch · OpenCV · MLflow · Google Colab

## Verified commands

Checked offline on 2026-11-19 from the repository root on Windows PowerShell with an existing `.venv`.
The report marks its sections as having no data when the catalog is absent. Use fresh output paths
or `--overwrite` when rerunning the benchmarks. See the [verification log](docs/README_VERIFICATION.md).

```powershell
$env:PYTHONUTF8 = '1'
.venv/Scripts/python.exe -m pytest --basetemp=.venv/pt-docs
.venv/Scripts/stormcast.exe segments
.venv/Scripts/stormcast.exe --help
.venv/Scripts/stormcast.exe report
.venv/Scripts/python.exe -m stormcast.ml.compare_runs --help
.venv/Scripts/python.exe -m stormcast.ml.showcase --help
.venv/Scripts/python.exe -m stormcast.serve --help
.venv/Scripts/python.exe scripts/package_for_colab.py
.venv/Scripts/python.exe -c "from dagster import Definitions; from stormcast.orchestration.dagster_defs import defs; Definitions.validate_loadable(defs)"
.venv/Scripts/python.exe scripts/bench_serve.py --grid 16 --runs 2 --warmup 1 --out .venv/readme-serving-smoke.json
.venv/Scripts/python.exe scripts/bench_serve.py --out .venv/readme-serving-default.json
.venv/Scripts/ruff.exe check .
.venv/Scripts/ruff.exe format --check src tests scripts
git diff --check
```
