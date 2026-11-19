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
| 9 | P2 | Segment selection can miss a segment for a very wide bounding box | The Ho Chi Minh City box selects `[4, 5]` (checked by a test and by the README command); wide boxes are not used |
| 14 | P2 | Cleaning the SatPy temp directory after one day can delete another concurrent day's extracted files | Only matters when partitions run concurrently with the same config; use one worker per config or per-day temp directories if parallel partitions are introduced |
