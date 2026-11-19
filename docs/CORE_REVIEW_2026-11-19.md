# Independent core review — 19 Nov 2026

A read-only review (Codex) of `grid`, `geos`, `align`, `quality`, `process`, `ml/{metrics,baselines,nowcast,dataset}`,
`pipeline` and `build_dataset` reported 15 defects with reproduction scripts. Each was reproduced before any change.
Fixes have a regression test in `tests/test_core_fixes.py`.

## Fixed

| # | Severity | Defect | Fix |
|---|---|---|---|
| 1 | P1 | Gold was assembled by band *position*: a reordered config relabelled one band's pixels as another's | select by band name; reject silver whose bands differ from the config (silver without a band coordinate keeps positional meaning) |
| 2 | P1 | Appended days could be encoded in a different time unit than the first day, reading back as year 1865 | all datetime coordinates pinned to millisecond resolution |
| 3 | P1 | A failed rebuild deleted the previous good Zarr first | write beside the old store and swap only when complete |
| 5 | P1 | Band statistics: a constant band gave `std = 0` (target differences became 3e38); an all-NaN band gave NaN statistics | all-NaN band raises; zero spread uses unit scale |
| 7 | P1 | A failed re-download wrote an empty silver partition over frames already processed OK | earlier OK rows are kept unless the timestep was reprocessed OK |
| 8 | P2 | Appending a day dropped the store's grid attributes | attributes carried into every append |
| 9 | P2 | Segment selection missed a segment for a wide bounding box (only 6 points were sampled) | sample a 17x17 grid over the box; the Ho Chi Minh City result stays `[4, 5]` |
| 10 | P2 | `pair_frames` failed when radar times were tz-aware and satellite times naive UTC | both normalised to UTC naive |
| 11 | P2 | QC reported a whole day missing for tz-aware UTC timestamps | normalised before comparing |
| 12 | P2 | Optical flow with `float16` input overflowed in `nanmean` | computed in float32 |
| 13 | P2 | Duplicate frame times silently remapped windows to another frame | `ValueError` naming the duplicates |
| 15 | P3 | A frame with exactly `max_nan_fraction` NaN was rejected (float error) | NaN fraction computed from integer counts |

## Not changed (documented)

| # | Severity | Reported | Why it is left |
|---|---|---|---|
| 4 | P1 | The legacy `sat_to_radar` path can share frames/labels across a split boundary at midnight | The satellite nowcasting path (`ml/nowcast.py`) already keeps whole windows inside one split. The radar path needs radar data that this repository does not have, so it cannot be verified here |
| 6 | P1 | Passing a validity mask changes how CSI/POD/FAR treat NaN/Inf forecasts | Radar path only (`ml/train.py`); same reason as above |
| 14 | P2 | Cleaning the SatPy temp directory after one day can delete another concurrent day's extracted files | Only matters when partitions run concurrently with the same config; use one worker per config or per-day temp directories if parallel partitions are introduced |

## Round 3 (20/11/2026) — ingest, process, config, CLI, serve

Codex read the modules not covered before (read-only); Claude re-ran every script. Fixed, each with a regression test in `tests/test_core_fixes_round3.py` (+ `tests/test_serve.py`):

- Sub-second radar volumes shared one silver file (`radar_YYYYMMDD_HHMMSS.nc`) and the second took the first's CAPPI — names now carry the microseconds when non-zero.
- Parquet partitions, radar silver files and Himawari downloads used one fixed temp name, so concurrent writers could publish each other's bytes or delete each other's file — temp names are now unique per call.
- `.gz` volumes (readable by Py-ART) were skipped by the radar index; only `.tar.gz` archives are skipped now.
- A `%z` filename timestamp was treated as local time and then crashed the index when mixed with header times — it is normalised to naive UTC.
- Dagster `pairs` only depended on the same day of `radar_frames` although `align` reads the neighbouring days — now `TimeWindowPartitionMapping(-1, +1)`.
- CLI accepted `--start > --end` and `--start ""` (silently the default) — both rejected.
- Config accepted `himawari.bands: B13` (a string), `download_workers: 0`, `grid.resolution_m: .inf`, NaN `ml.bt_thresholds_k` — all rejected with the key name.
- Report counted failed downloads in "GB downloaded" and labelled the cadence "10-min" for a 15-min schedule.
- `/v1/forecast` accepted sub-nanosecond offsets by truncating them — now 422.

Not changed: concurrent writers of the same day partition still follow last-writer-wins (documented behaviour of `write_partition`).

## Round 4 (20/11/2026) — training, compare_runs, showcase, Dagster report

Codex read `ml/train_nowcast.py`, `ml/train.py`, `ml/compare_runs.py`, `ml/showcase.py`, `serve/__main__.py`, `orchestration/*`; 9 findings, all reproduced by Claude first. Tests: `tests/test_core_fixes_round3.py`.

- Train/val/test configs sharing days trained on the test windows → both trainers now refuse overlapping `ml.split` ranges.
- `--max-train-batches -1` skipped every update yet saved the untrained model with a CSI → negative values rejected (CLI and `ml.max_train_batches`).
- MAE was `0.0` when no valid pixel pair existed → `NaN` ("unknown").
- Thresholds 235 and 234.9999 both formatted as `csi@235K` and overwrote each other → `threshold_key` keeps the exact value when `:g` would lose it.
- `model_fss@35_9km` always used a 9-cell window (27 km at 3 km spacing) → window follows `grid.resolution_m`.
- The radar trainer crashed after epoch 1 when `thresholds_dbz` had no 35 → refused up front.
- `compare_runs` left `result.md` behind when the PNG path was bad, blocking the corrected re-run → output folders are checked first and partial outputs are removed.
- `data_quality_report` lineage ignored radar and pair catalogs it reads → it depends on all of them.
- `showcase --time` accepted sub-nanosecond offsets → rejected.

Not verified: determinism on GPU (the environment has CPU PyTorch only).
