# Figure provenance

| Image | What it is | Date | Data | SHA-256 |
|---|---|---|---|---|
| `../../../reports/smoke_himawari_20250801_0800.png` | B13 and B08 brightness temperature on the 256x256 km grid, a smoke test of the ingest and regrid steps | produced 2025-10-16 (committed with the repo) | Himawari-9 AHI L1b, 2025-08-01 08:00 UTC, segments 4-5, public NOAA `noaa-himawari9` bucket | `05d6ac11ec46c9ba4a15b08c7d40d373ae47eef26f9b07a98e96df933b7c71ad` |

No trained checkpoint or gold Zarr dataset is stored in the repository, so the observed vs U-Net vs
optical-flow vs persistence panels (`python -m stormcast.ml.showcase`) and the CSI comparison
(`python -m stormcast.ml.compare_runs`) were not regenerated here, and no such figure is shown.
