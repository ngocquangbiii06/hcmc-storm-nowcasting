"""Compare CSI and effective settings from saved satellite nowcasting runs."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from shutil import copy2
from tempfile import NamedTemporaryFile, TemporaryDirectory

import yaml

BASELINES = {"optical_flow": "Optical flow", "persistence": "Persistence"}
METADATA_SETTINGS = {"seed": "ml.seed", "bands": "himawari.bands", "git_commit": "git_commit"}

Scores = dict[tuple[float, int], float | None]


@dataclass
class Run:
    name: str
    methods: dict[str, Scores]
    settings: dict[str, object]


@dataclass
class Series:
    label: str
    scores: Scores
    baseline: bool = False


def as_mapping(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    return value


def flatten_settings(config: dict, prefix: str = "") -> dict[str, object]:
    settings = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            settings.update(flatten_settings(value, f"{name}."))
        else:
            settings[name] = value
    return settings


def read_scores(per_lead: object, method: str) -> Scores:
    scores = {}
    for lead_key, entry in as_mapping(per_lead, method).items():
        lead = re.fullmatch(r"\+(\d+)min", lead_key)
        if not lead:
            raise ValueError(f"invalid lead time {lead_key!r} in {method}, expected e.g. '+10min'")
        for metric, value in as_mapping(entry, f"{method}.{lead_key}").items():
            if not metric.startswith("csi@"):
                continue
            field = f"{method}.{lead_key}.{metric}"
            if not metric.endswith("K"):
                raise ValueError(f"invalid CSI key {field!r}, expected e.g. 'csi@235K'")
            threshold = float(metric[4:-1])
            if not math.isfinite(threshold):
                raise ValueError(f"invalid BT threshold in {field}")
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"{field} must be a number or null")
            scores[threshold, int(lead[1])] = value if value is not None and math.isfinite(value) else None
    return scores


def run_labels(directories: list[Path]) -> list[str]:
    paths = [Path(os.path.abspath(directory)).parts for directory in directories]
    suffix_counts = Counter(parts[-length:] for parts in paths for length in range(1, len(parts) + 1))
    repeated = Counter()
    labels = []
    for parts in paths:
        for length in range(1, len(parts) + 1):
            suffix = parts[-length:]
            if suffix_counts[suffix] == 1:
                break
        label = Path(*suffix).as_posix()
        if suffix_counts[suffix] > 1:
            repeated[label] += 1
            label = f"{label} ({repeated[label]})"
        labels.append(label)
    return labels


def read_run(directory: Path, split: str, label: str | None = None) -> Run:
    try:
        metrics_path = directory / "metrics.json"
        metrics = as_mapping(json.loads(metrics_path.read_text(encoding="utf-8")), "metrics.json")
        if split not in metrics:
            raise ValueError(f"split {split!r} is missing from metrics.json")
        methods = as_mapping(metrics[split], f"split {split!r} in metrics.json")
        if "unet" not in methods:
            raise ValueError(f"split {split!r} has no 'unet' results in metrics.json")
        scores = {method: read_scores(methods[method], method) for method in ("unet", *BASELINES) if method in methods}

        config_path = directory / "config.yaml"
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            config = None  # Runs saved before effective configs were added only have metrics.json.
        settings = flatten_settings(as_mapping(config, "config.yaml")) if config is not None else {}
        for key, value in as_mapping(metrics.get("config", {}), "metrics.json config").items():
            settings[f"ml.{key}"] = value
        for key, name in METADATA_SETTINGS.items():
            if key in metrics:
                settings[name] = metrics[key]
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{directory}: {exc}") from exc
    return Run(directory.name if label is None else label, scores, settings)


def comparison_series(runs: list[Run]) -> list[Series]:
    series = [Series(run.name, run.methods["unet"]) for run in runs]
    for method, label in BASELINES.items():
        available = [run for run in runs if method in run.methods]
        if not available:
            continue
        first = available[0].methods[method]
        if len(available) == len(runs) and all(run.methods[method] == first for run in available):
            series.append(Series(label, first, baseline=True))
        else:
            series.extend(Series(f"{label} ({run.name})", run.methods[method], baseline=True) for run in available)
    return series


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    escaped = [[cell.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>") for cell in row] for row in lines]
    return "\n".join("| " + " | ".join(row) + " |" for row in escaped)


def setting_cell(value: object) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def render_markdown(
    runs: list[Run], split: str, series: list[Series], thresholds: list[float], leads: list[int]
) -> str:
    rows = []
    has_blank = False
    for threshold in thresholds:
        for lead in leads:
            values = [item.scores.get((threshold, lead)) for item in series]
            has_blank |= None in values
            rows.append([f"{threshold:g}", f"+{lead}", *["" if value is None else f"{value:.3f}" for value in values]])
    sections = [
        f"## CSI ({split})",
        markdown_table(["BT threshold (K)", "Lead (min)", *[s.label for s in series]], rows),
    ]
    if has_blank:
        sections.append("Blank CSI cells indicate missing or undefined scores.")

    differences = []
    for key in sorted({key for run in runs for key in run.settings}):
        cells = [setting_cell(run.settings.get(key)) for run in runs]
        if len(set(cells)) > 1:
            differences.append([key, *cells])
    if differences:
        sections.extend(
            ["### Configuration differences", markdown_table(["Setting", *[run.name for run in runs]], differences)]
        )
    return "\n\n".join(sections) + "\n"


def render_png(series: list[Series], thresholds: list[float], leads: list[int]) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, len(thresholds), figsize=(4.2 * len(thresholds), 3.6), squeeze=False, sharey=True, constrained_layout=True
    )
    try:
        for ax, threshold in zip(axes[0], thresholds, strict=True):
            for item in series:
                ax.plot(
                    leads,
                    [item.scores.get((threshold, lead)) for lead in leads],
                    marker="o",
                    linestyle="--" if item.baseline else "-",
                    label=item.label,
                )
            ax.set_xlabel("Lead time (min)")
            ax.set_title(f"BT ≤ {threshold:g} K")
            ax.grid(alpha=0.3)
        axes[0, 0].set_ylabel("CSI")
        axes[0, 0].legend()
        with BytesIO() as buffer:
            fig.savefig(buffer, format="png", dpi=120)
            return buffer.getvalue()
    finally:
        plt.close(fig)


def replace_outputs(paths: list[Path], outputs: list[bytes]) -> None:
    with ExitStack() as cleanup, ExitStack() as rollback:
        staged = []
        for path, content in zip(paths, outputs, strict=True):
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                cleanup.callback(temp.unlink, missing_ok=True)
                stream.write(content)
            staged.append((path, temp))

        # A replacement is atomic for one file. Keep earlier outputs recoverable
        # until the final replacement succeeds.
        for path, temp in staged[:-1]:
            if path.exists() or path.is_symlink():
                backup = Path(cleanup.enter_context(TemporaryDirectory(dir=path.parent))) / path.name
                copy2(path, backup, follow_symlinks=False)
                os.replace(temp, path)
                rollback.callback(os.replace, backup, path)
            else:
                os.replace(temp, path)
                rollback.callback(path.unlink, missing_ok=True)
        path, temp = staged[-1]
        os.replace(temp, path)
        rollback.pop_all()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", metavar="RUN_DIR", nargs="+", type=Path)
    parser.add_argument("--out-md", required=True, type=Path)
    parser.add_argument("--out-png", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = parser.parse_args(argv)

    paths = [args.out_md] if args.out_png is None else [args.out_md, args.out_png]
    try:
        if len({path.resolve() for path in paths}) != len(paths):
            raise ValueError("--out-md and --out-png must be different files")
        for path in paths:
            if not args.overwrite and path.exists():
                raise FileExistsError(path)
        labels = run_labels(args.run_dirs)
        runs = [read_run(directory, args.split, label) for directory, label in zip(args.run_dirs, labels, strict=True)]
        series = comparison_series(runs)
        pairs = {pair for item in series for pair in item.scores}
        if not pairs:
            raise ValueError(f"no CSI scores found in split {args.split!r}")
        thresholds = sorted({threshold for threshold, _ in pairs}, reverse=True)
        leads = sorted({lead for _, lead in pairs})
        outputs = [render_markdown(runs, args.split, series, thresholds, leads).encode("utf-8")]
        if args.out_png is not None:
            outputs.append(render_png(series, thresholds, leads))
        for path in paths:
            if not path.parent.is_dir():
                raise ValueError(f"output folder {path.parent} does not exist")
        if args.overwrite:
            replace_outputs(paths, outputs)
        else:
            created = []
            try:
                for path, content in zip(paths, outputs, strict=True):
                    with path.open("xb") as stream:
                        created.append(path)
                        stream.write(content)
            except BaseException:
                for path in created:  # a failed run must not block the corrected re-run
                    path.unlink(missing_ok=True)
                raise
    except FileExistsError as exc:
        parser.error(f"{exc.filename or exc} already exists; use --overwrite to replace it")
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
