# README verification

Verified on 2026-11-19 from the repository root on branch `improve/bench-serve`, using Windows PowerShell,
the existing `.venv` (Python 3.11.17), and `$env:PYTHONUTF8 = '1'`. The README's bare Python commands
used `.venv/Scripts/python.exe` and its console scripts used the executables in `.venv/Scripts`.

## Commands run

| Command as run | Status | Result |
|---|---|---|
| `.venv/Scripts/stormcast.exe segments` | PASS | Printed `[4, 5]`. |
| `.venv/Scripts/stormcast.exe --help` | PASS | Printed the top-level help. |
| `.venv/Scripts/stormcast.exe report` | PASS | Printed the report path. With no catalog, the report contains no data. |
| `.venv/Scripts/python.exe -m stormcast.ml.compare_runs --help` | PASS | Printed help for the comparison CLI. |
| `.venv/Scripts/python.exe -m stormcast.ml.showcase --help` | PASS | Printed help for the showcase CLI. |
| `.venv/Scripts/python.exe -m stormcast.serve --help` | PASS | Printed help for the serving CLI. |
| `.venv/Scripts/python.exe scripts/package_for_colab.py` | PASS | Created the Colab ZIP. Its contents passed a ZIP integrity check. |
| `.venv/Scripts/python.exe -c "from dagster import Definitions; from stormcast.orchestration.dagster_defs import defs; Definitions.validate_loadable(defs)"` | PASS | Validated the definitions with the installed Dagster library. |
| `.venv/Scripts/python.exe scripts/bench_serve.py --grid 16 --runs 2 --warmup 1 --out .venv/readme-serving-smoke.json` | PASS | Generated the synthetic CPU latency JSON for both forecast endpoints. |
| `.venv/Scripts/python.exe scripts/bench_serve.py --out .venv/readme-serving-default.json` | PASS | Generated the synthetic CPU latency JSON for both forecast endpoints with default settings. |
| `.venv/Scripts/dagster.exe dev -f src/stormcast/orchestration/dagster_defs.py` | FAIL | `dagster-webserver` is missing. Dagster exited at its dependency check before launching services. The README now calls out the webserver requirement and includes the verified offline asset check. |
| `.venv/Scripts/python.exe -m pip --version` | FAIL | The existing environment has no `pip` module. The README now points readers with a provisioned `.venv` to the PowerShell commands. |
| `.venv/Scripts/python.exe -m pytest --basetemp=.venv/pt-docs` | PASS | 85 passed with 2 warnings. |
| `.venv/Scripts/ruff.exe check .` | PASS | Repository lint check from CI. |
| `.venv/Scripts/ruff.exe format --check src tests scripts` | PASS | Repository format check from CI. |
| `git diff --check` | PASS | No output. |

The report output was moved into `.venv` after the check. The generated Colab ZIP was saved in `.venv`,
and the existing `dist/stormcast-code.zip` was restored and hash-checked. The benchmarks used in-process
requests with synthetic Zarr data and wrote their JSON reports to `.venv`.

## Commands requiring unavailable inputs or services

| README section | Command or action | Status | Reason |
|---|---|---|---|
| Quickstart | `mamba env create -f environment.yml` | Not verified | Mamba is unavailable and a fresh environment would need packages from conda-forge. |
| Quickstart | `conda activate stormcast` | Not verified | Conda and the `stormcast` Conda environment are required. This checkout was tested with its existing `.venv`. |
| Quickstart | `pip install -e ".[dev,orchestration,ml]"` | Not verified | Package installation was out of scope. The existing `.venv` has no `pip` module. |
| Quickstart | `stormcast himawari-download --start 2025-08-01 --end 2025-08-01` | Not verified | Requires network access to NOAA S3 and writes raw satellite data. |
| Quickstart | `stormcast himawari-process  --start 2025-08-01 --end 2025-08-01` | Not verified | Requires downloaded Himawari HSD files. |
| Quickstart | `stormcast build-sat` in `stormcast build-sat && stormcast report` | Not verified | Requires processed Himawari catalog entries and frames. The report step was run independently with no catalog. |
| Quickstart | `python -m stormcast.ml.train_nowcast` | Not verified | Requires the real satellite Zarr. |
| Results | `python -m stormcast.ml.compare_runs runs/A runs/B runs/C --out-md compare.md --out-png compare.png` | Not verified | Requires the saved Kaggle run directories. |
| Quickstart | `python -m stormcast.ml.showcase --config configs/default.yaml --run-dir runs/nowcast-YYYYMMDD-HHMMSS --time "2025-08-28 08:00" --out showcase.png` | Not verified | Requires a trained run and matching real satellite Zarr. The `--out showcase.gif` variant has the same inputs. |
| Quickstart | Kaggle and Colab notebooks and the Colab ZIP upload | Not verified | Require cloud execution, network, real data and, for the documented Kaggle training run, a GPU. Creating the ZIP was verified offline. |
| Radar branch | `stormcast radar-index --archive radar.zip` | Not verified | Requires the real radar archive. |
| Radar branch | `stormcast radar-process` | Not verified | Requires the indexed radar volumes. |
| Radar branch | `stormcast align` | Not verified | Requires processed radar and satellite frames. |
| Radar branch | `stormcast build` | Not verified | Requires the aligned radar and satellite pairs. |
| Radar branch | `python -m stormcast.ml.train` | Not verified | Requires the paired radar and satellite Zarr. |
| Serve a forecast | `pip install -e ".[ml,serve]"` | Not verified | Package installation was out of scope. The existing `.venv` has no `pip` module. |
| Serve a forecast | `python -m stormcast.serve --config configs/default.yaml --run-dir runs/nowcast-YYYYMMDD-HHMMSS` | Not verified | Requires a trained checkpoint, its matching real satellite Zarr and a listening server. |
| Serve a forecast | `curl "http://127.0.0.1:8100/v1/runs/info"` | Not verified | Requires the forecast server running with those artifacts. |
| Serve a forecast | `curl "http://127.0.0.1:8100/v1/forecast?time=2025-08-14T06:00"` | Not verified | Requires the forecast server and the real input and lead frames. |
| Serve a forecast | `curl "http://127.0.0.1:8100/v1/forecast.png?time=2025-08-14T06:00" -o forecast.png` | Not verified | Requires the forecast server and the real input and lead frames. |

## Terminal output

The blocks below preserve stdout and stderr. Commands with no output are identified with their exit code.

### `.venv/Scripts/stormcast.exe segments`

Exit code 0.

```text
[4, 5]
```

### `.venv/Scripts/stormcast.exe --help`

Exit code 0.

```text
usage: stormcast [-h] [--config CONFIG] [-v]
                 {himawari-download,himawari-process,radar-process,align,run-day,radar-index,build,build-sat,report,segments}
                 ...

Command line entry point: stormcast <step> [--start YYYY-MM-DD --end YYYY-MM-
DD]

positional arguments:
  {himawari-download,himawari-process,radar-process,align,run-day,radar-index,build,build-sat,report,segments}
    radar-index         index radar volumes (optionally unpack an archive
                        first)
    build               write the gold radar+satellite Zarr dataset from all
                        pairs
    build-sat           write the gold Himawari-only Zarr dataset (no radar
                        needed)
    report              write reports/data_quality.md
    segments            print the Himawari segments covering the grid

options:
  -h, --help            show this help message and exit
  --config CONFIG
  -v, --verbose
```

### `.venv/Scripts/stormcast.exe report`

Exit code 0.

```text
reports\data_quality.md
```

### `.venv/Scripts/python.exe -m stormcast.ml.compare_runs --help`

Exit code 0.

```text
usage: compare_runs.py [-h] --out-md OUT_MD [--out-png OUT_PNG]
                       [--split SPLIT] [--overwrite]
                       RUN_DIR [RUN_DIR ...]

Compare CSI and effective settings from saved satellite nowcasting runs.

positional arguments:
  RUN_DIR

options:
  -h, --help         show this help message and exit
  --out-md OUT_MD
  --out-png OUT_PNG
  --split SPLIT
  --overwrite        replace existing output files
```

### `.venv/Scripts/python.exe -m stormcast.ml.showcase --help`

Exit code 0.

```text
usage: showcase.py [-h] --config CONFIG --run-dir RUN_DIR --time TIME --out
                   OUT

Render one test window of satellite nowcasts.

options:
  -h, --help         show this help message and exit
  --config CONFIG    training config YAML
  --run-dir RUN_DIR  run directory containing best.pt
  --time TIME        nominal UTC time of the last input frame
  --out OUT          output .png or .gif
```

### `.venv/Scripts/python.exe -m stormcast.serve --help`

Exit code 0.

```text
usage: __main__.py [-h] --config CONFIG --run-dir RUN_DIR [--host HOST]
                   [--port PORT]

Serve satellite forecasts from a local training run.

options:
  -h, --help         show this help message and exit
  --config CONFIG    training config YAML
  --run-dir RUN_DIR  run directory containing best.pt
  --host HOST
  --port PORT
```

### `.venv/Scripts/python.exe scripts/package_for_colab.py`

Exit code 0.

```text
D:\hcmc-storm-nowcasting\dist\stormcast-code.zip (55 kB)
```

### `.venv/Scripts/python.exe -c "from dagster import Definitions; from stormcast.orchestration.dagster_defs import defs; Definitions.validate_loadable(defs)"`

Exit code 0.

No output.

### `.venv/Scripts/python.exe scripts/bench_serve.py --grid 16 --runs 2 --warmup 1 --out .venv/readme-serving-smoke.json`

Exit code 0.

```text
D:\hcmc-storm-nowcasting\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
  from starlette.testclient import TestClient as TestClient  # noqa
```

### `.venv/Scripts/dagster.exe dev -f src/stormcast/orchestration/dagster_defs.py`

Exit code 2.

```text
D:\hcmc-storm-nowcasting\.venv\Lib\site-packages\click\core.py:910: SupersessionWarning: Function `dev_command` is superseded and its usage is discouraged. Use 'dg dev' instead.
  return callback(*args, **kwargs)
Usage: dagster dev [OPTIONS]
Try 'dagster dev --help' for help.

Error: The dagster-webserver Python package must be installed in order to use the dagster dev command. If you're using pip, you can install the dagster-webserver package by running "pip install dagster-webserver" in your Python environment.
```

### `.venv/Scripts/python.exe -m pip --version`

Exit code 1.

```text
D:\hcmc-storm-nowcasting\.venv\Scripts\python.exe: No module named pip
```

### `.venv/Scripts/python.exe scripts/bench_serve.py --out .venv/readme-serving-default.json`

Exit code 0.

```text

```

### Synthetic artifact checks

The JSON checks asserted the grid size, run and warm-up counts, both forecast endpoints, and the
number of samples in each report. The ZIP check verified its CRCs and required code paths. All three
checks exited with code 0 and printed these paths.

```text
.venv/readme-serving-smoke.json
.venv/readme-serving-default.json
.venv/readme-stormcast-code.zip
```

### `.venv/Scripts/python.exe -m pytest --basetemp=.venv/pt-docs`

Exit code 0.

```text
........................................................................ [ 84%]
.............                                                            [100%]
============================== warnings summary ===============================
.venv\Lib\site-packages\fastapi\testclient.py:1
  D:\hcmc-storm-nowcasting\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

.venv\Lib\site-packages\_pytest\cacheprovider.py:469
  D:\hcmc-storm-nowcasting\.venv\Lib\site-packages\_pytest\cacheprovider.py:469: PytestCacheWarning: could not create cache path D:\hcmc-storm-nowcasting\.pytest_cache\v\cache\nodeids: [WinError 5] Access is denied: 'D:\\hcmc-storm-nowcasting\\.pytest_cache\\v\\cache'
    config.cache.set("cache/nodeids", sorted(self.cached_nodeids))

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
85 passed, 2 warnings in 370.70s (0:06:10)
```

### `.venv/Scripts/ruff.exe check .`

Exit code 0.

```text
All checks passed!
```

### `.venv/Scripts/ruff.exe format --check src tests scripts`

Exit code 0.

```text
54 files already formatted
```

### `git diff --check`

Exit code 0. No output.
