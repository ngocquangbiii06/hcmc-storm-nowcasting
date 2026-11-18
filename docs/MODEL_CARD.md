# Model card for the HCMC satellite nowcasting U-Net

## Model details

This PyTorch U-Net uses an encoder with max pooling and a decoder with transposed convolutions and concatenated skip connections. Each `DoubleConv` block applies convolutions with kernel size `3`, batch normalization, and ReLU. The model uses depth `4` and a base width of `32` channels. A pointwise convolution produces the residuals, with the sigmoid disabled for nowcasting. [`src/stormcast/ml/unet.py` (`DoubleConv`, `UNet`)](../src/stormcast/ml/unet.py), [`configs/default.yaml` (`ml.base_channels`)](../configs/default.yaml), [`src/stormcast/ml/train_nowcast.py` (`main`)](../src/stormcast/ml/train_nowcast.py)

- **Input.** The dataset stacks `4` brightness-temperature frames (`t-30`, `t-20`, `t-10`, `t`, in minutes) along the channel axis. Each frame contains the `5` configured bands `B08`, `B13`, `B14`, `B15`, and `B16`. [`configs/default.yaml` (`himawari.bands`, `ml.input_steps`)](../configs/default.yaml), [`src/stormcast/ml/nowcast.py` (`FRAME_STEP`, `SatNowcastDataset`)](../src/stormcast/ml/nowcast.py), [`src/stormcast/ml/train_nowcast.py` (module docstring)](../src/stormcast/ml/train_nowcast.py)
- **Output.** The model predicts `6` residual maps for the `B13` brightness temperature, with lead times from `+10` through `+60 min` at `10`-minute intervals. Each residual is added to the last normalized target-band frame. Evaluation converts the forecast back to kelvin. [`configs/default.yaml` (`ml.lead_steps`, `ml.target_band`)](../configs/default.yaml), [`src/stormcast/ml/nowcast.py` (`FRAME_STEP`, `SatNowcastDataset`)](../src/stormcast/ml/nowcast.py), [`src/stormcast/ml/train_nowcast.py` (`main`, `forward`, `evaluate`)](../src/stormcast/ml/train_nowcast.py)
- **Normalization.** The trainer samples up to `300` last-input frames from training windows without replacement using `ml.seed`, which defaults to `0`. It computes each band's mean and standard deviation across sampled frames and spatial pixels, ignoring NaNs. Inputs and targets are standardized by band, and NaNs in the standardized arrays are filled with `0.0`. A finite-target mask identifies valid targets. [`src/stormcast/ml/dataset.py` (`band_stats`)](../src/stormcast/ml/dataset.py), [`src/stormcast/ml/train_nowcast.py` (`main`)](../src/stormcast/ml/train_nowcast.py), [`src/stormcast/ml/nowcast.py` (`SatNowcastDataset.__getitem__`)](../src/stormcast/ml/nowcast.py)
- **Loss and optimization.** The trainer minimizes weighted L1 error in normalized units. Each valid target pixel has a base weight of `1`, with `4.0` added when its observed temperature is at or below `235 K`. Invalid targets receive zero weight, and the sum of weights is clamped to at least `1.0` before division. Training uses AdamW with a cosine annealing schedule. The defaults are batch size `16`, learning rate `0.001`, and `30` epochs. [`src/stormcast/ml/train_nowcast.py` (`COLD_WEIGHT`, `weighted_l1`, `main`)](../src/stormcast/ml/train_nowcast.py), [`configs/default.yaml` (`ml.bt_thresholds_k`, `ml.batch_size`, `ml.lr`, `ml.epochs`)](../configs/default.yaml)

## Intended use

Research and evaluation of short-range satellite brightness-temperature forecasts for convective cloud tops over Ho Chi Minh City. The forecast maps support cold-cloud verification against the same satellite target used for training. [`README.md` (Results, Nowcasting skill)](../README.md#nowcasting-skill-held-out-days-2731-aug-591-forecast-windows), [`src/stormcast/ml/train_nowcast.py` (`evaluate`)](../src/stormcast/ml/train_nowcast.py)

## Out-of-scope

Direct forecasts of rainfall, lightning, or radar reflectivity are outside the scope of this model card. Validation for operational warning decisions is not recorded in this repository. [`configs/default.yaml` (`ml.task`, `ml.target_band`)](../configs/default.yaml), [`README.md` (Limitations)](../README.md#limitations)

## Training data

- The configured source is Himawari imagery on a `256x256` grid centered on the Nha Be radar, with `1 km` pixels. The pipeline reported `4,393 / 4,393 (100%)` frames passing QC for August 2025. This count covers the monthly pipeline dataset. [`configs/default.yaml` (`grid`, `himawari`)](../configs/default.yaml), [`README.md` (Results, Data pipeline)](../README.md#data-pipeline-august-2025-one-kaggle-cpu-run)
- The notebook merges the ingest catalogs, keeps the last entry for duplicate nominal timestamps, filters for `status == 'ok'`, and builds the satellite Zarr store. New runs record the fitted normalization values in Zarr band order and the window counts for all three splits in `metrics.json`. The repository has no record of the fitted normalization values or the training-window count for the run reported in the README. [`notebooks/kaggle_train_nowcast.ipynb` (cell that merges the catalogs and calls `build_sat_zarr`)](../notebooks/kaggle_train_nowcast.ipynb), [`src/stormcast/ml/train_nowcast.py` (`main`)](../src/stormcast/ml/train_nowcast.py)

## Evaluation data & split

| Split | Inclusive date range | Source |
|---|---|---|
| Training | `2025-08-01` through `2025-08-21` | [`configs/default.yaml` (`ml.split.train`)](../configs/default.yaml) |
| Validation | `2025-08-22` through `2025-08-26` | [`configs/default.yaml` (`ml.split.val`)](../configs/default.yaml) |
| Test | `2025-08-27` through `2025-08-31` | [`configs/default.yaml` (`ml.split.test`)](../configs/default.yaml) |

The dates define contiguous day blocks. Every input and target timestamp must fall inside its split, and a missing frame excludes the entire window. The trainer selects the checkpoint with the highest mean validation CSI across lead times at `235 K`, then reloads it to evaluate the test split. The README reports `591` held-out forecast windows. The validation-window count is not recorded in this repository. [`src/stormcast/ml/nowcast.py` (`window_indices`)](../src/stormcast/ml/nowcast.py), [`src/stormcast/ml/train_nowcast.py` (`mean_csi`, `main`)](../src/stormcast/ml/train_nowcast.py), [`configs/default.yaml` (`ml.bt_thresholds_k`)](../configs/default.yaml), [`README.md` (Results, Nowcasting skill)](../README.md#nowcasting-skill-held-out-days-2731-aug-591-forecast-windows)

## Metrics

- **Critical Success Index (CSI).** Cold-cloud events are thresholded at `B13 ≤ 235 K` for convective cloud and `B13 ≤ 220 K` for deep convection. For each lead and threshold, CSI divides pooled hits by the sum of hits, misses, and false alarms. Higher is better. [`README.md` (Results, Nowcasting skill)](../README.md#nowcasting-skill-held-out-days-2731-aug-591-forecast-windows), [`src/stormcast/ml/train_nowcast.py` (`evaluate`)](../src/stormcast/ml/train_nowcast.py), [`src/stormcast/ml/metrics.py` (`Contingency`)](../src/stormcast/ml/metrics.py)
- **Mean absolute error (MAE).** For each lead, absolute brightness-temperature errors in kelvin are summed and divided by the count of pixels with finite predictions and targets. The same validity mask applies to CSI. Lower MAE is better. [`src/stormcast/ml/train_nowcast.py` (`evaluate`, `plot_skill`)](../src/stormcast/ml/train_nowcast.py)

## Results

The README reports training for `30` epochs on a Kaggle `T4`. All thresholds, lead times, and scores in the table below are from the same Results subsection. [`README.md` (Results, Nowcasting skill)](../README.md#nowcasting-skill-held-out-days-2731-aug-591-forecast-windows)

| Method | CSI ≤ 235 K, +10 min | CSI ≤ 235 K, +30 min | CSI ≤ 235 K, +60 min | CSI ≤ 220 K, +60 min | MAE +60 min (K) |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.839 | 0.678 | 0.539 | 0.420 | 12.4 |
| Optical flow (Farneback) | 0.873 | 0.713 | 0.557 | 0.442 | 12.0 |
| U-Net | 0.913 | 0.806 | 0.678 | 0.601 | 8.4 |

Scores for the remaining lead and metric combinations are not recorded in this repository. [`README.md` (Results, Nowcasting skill)](../README.md#nowcasting-skill-held-out-days-2731-aug-591-forecast-windows)

## Baselines

- **Persistence.** Repeats the latest observed target-band map at every forecast lead. [`src/stormcast/ml/baselines.py` (`persistence`)](../src/stormcast/ml/baselines.py), [`src/stormcast/ml/train_nowcast.py` (`evaluate`)](../src/stormcast/ml/train_nowcast.py)
- **Optical flow.** Estimates Farneback motion between the previous and latest target-band maps, then advects the latest map at each lead using the same motion field. [`src/stormcast/ml/baselines.py` (`optical_flow_forecast`)](../src/stormcast/ml/baselines.py), [`src/stormcast/ml/train_nowcast.py` (`evaluate`)](../src/stormcast/ml/train_nowcast.py)

## Limitations & risks

- The reported experiment covers August 2025 wet-season data. Performance in other months, seasons, or regions is not recorded in this repository. [`README.md` (Results, Data pipeline and Nowcasting skill)](../README.md#results)
- Cloud-top brightness temperature is a proxy for convection. The dataset lacks lightning and rain-gauge labels, and uncorrected parallax can displace tall cloud tops. [`README.md` (Limitations)](../README.md#limitations)
- The evaluation excludes windows with missing timestamps and masks invalid pixels. Forecast skill during data gaps and uncertainty estimates for the reported scores are not recorded in this repository. [`src/stormcast/ml/nowcast.py` (`window_indices`)](../src/stormcast/ml/nowcast.py), [`src/stormcast/ml/train_nowcast.py` (`evaluate`)](../src/stormcast/ml/train_nowcast.py)

## How to reproduce

With the project and its ML dependencies installed, place the prepared satellite Zarr dataset at the path specified by `ml.sat_zarr_path` in the default config and run the command below. The Kaggle notebook documents the workflow for merging existing ingest outputs, building the Zarr store, and training with its generated config. [`configs/default.yaml` (`ml.sat_zarr_path`)](../configs/default.yaml), [`src/stormcast/ml/train_nowcast.py` (module docstring and `main`)](../src/stormcast/ml/train_nowcast.py), [`notebooks/kaggle_train_nowcast.ipynb` (setup, Zarr build, and full training cells)](../notebooks/kaggle_train_nowcast.ipynb)

```bash
python -m stormcast.ml.train_nowcast --config configs/default.yaml
```

The trainer saves `best.pt`, `metrics.json`, and the effective `config.yaml` in a timestamped run directory and writes `skill_vs_lead.png` when Matplotlib is available. New runs use `ml.seed` to seed Python, NumPy, and PyTorch and record it in `metrics.json` with the PyTorch version and the Git commit when available. The repository has no record of the global seed or trained checkpoint for the run reported in the README. [`src/stormcast/ml/train_nowcast.py` (`main`, `plot_skill`)](../src/stormcast/ml/train_nowcast.py), [`src/stormcast/ml/training.py` (`start_run`, `run_metadata`)](../src/stormcast/ml/training.py), [`notebooks/kaggle_train_nowcast.ipynb` (full training and results cells)](../notebooks/kaggle_train_nowcast.ipynb)
