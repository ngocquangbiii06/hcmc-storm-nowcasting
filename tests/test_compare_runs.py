import json
import subprocess
import sys

import pytest
import yaml

from stormcast.ml import compare_runs


def write_run(tmp_path, name, test, *, config=None, **metadata):
    run_dir = tmp_path / name
    run_dir.mkdir()
    metrics = {"test": test, "history": [], **metadata}
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    if config is not None:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return run_dir


def compare(*args):
    return subprocess.run(
        [sys.executable, "-m", "stormcast.ml.compare_runs", *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_compares_csi_and_effective_config(tmp_path):
    baselines = {
        "optical_flow": {
            "+30min": {"csi@235K": 0.3456, "csi@220K": 0.2345},
            "+10min": {"csi@235K": 0.4567, "csi@220K": 0.3456},
        },
        "persistence": {
            "+10min": {"csi@235K": 0.3521, "csi@220K": 0.2456},
            "+30min": {"csi@235K": 0.2345, "csi@220K": 0.1234},
        },
    }
    a = write_run(
        tmp_path,
        "A",
        {
            "unet": {
                "+30min": {"csi@220K": 0.3654, "mae_k": 3, "csi@235K": 0.4876},
                "+10min": {"csi@220K": 0.4321, "mae_k": 2, "csi@235K": 0.5678},
            },
            **baselines,
        },
        config={"ml": {"input_steps": 3, "target_band": "B13", "seed": 11}, "himawari": {"bands": ["B13", "B08"]}},
        bands=["B08", "B13"],
        seed=17,
        git_commit="a" * 40,
    )
    b = write_run(
        tmp_path,
        "B",
        {
            "unet": {
                "+10min": {"csi@235K": 0.5176, "csi@220K": 0.3912},
                "+30min": {"csi@235K": 0.4321, "csi@220K": 0.3198},
            },
            **baselines,
        },
        config={"ml": {"input_steps": 3, "target_band": "B13", "seed": 11}, "himawari": {"bands": ["B13"]}},
        git_commit="b" * 40,
    )
    for run_dir, input_steps in [(a, 4), (b, 2)]:
        metrics_path = run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["config"] = {"input_steps": input_steps, "lead_steps": 2, "base_channels": 32, "epochs": 1}
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    out = tmp_path / "compare.md"

    result = compare(a, b, "--out-md", out)

    assert result.returncode == 0, result.stderr
    report = out.read_text(encoding="utf-8")
    assert (
        "| BT threshold (K) | Lead (min) | A | B | Optical flow | Persistence |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| 235 | +10 | 0.568 | 0.518 | 0.457 | 0.352 |\n"
        "| 235 | +30 | 0.488 | 0.432 | 0.346 | 0.234 |\n"
        "| 220 | +10 | 0.432 | 0.391 | 0.346 | 0.246 |\n"
        "| 220 | +30 | 0.365 | 0.320 | 0.234 | 0.123 |"
    ) in report
    assert "| ml.input_steps | 4 | 2 |" in report
    assert "| ml.seed | 17 | 11 |" in report
    assert '| himawari.bands | ["B08", "B13"] | ["B13"] |' in report
    assert f"| git_commit | {'a' * 40} | {'b' * 40} |" in report
    assert all(key not in report for key in ("target_band", "base_channels", "mae_k"))


def test_leaves_missing_csi_cells_empty(tmp_path):
    a = write_run(
        tmp_path,
        "A",
        {
            "unet": {"+10min": {"csi@231.5K": 0.5}},
            "persistence": {"+10min": {"csi@231.5K": 0.4}},
        },
    )
    b = write_run(
        tmp_path,
        "B",
        {
            "unet": {"+20min": {"csi@219K": 0.0, "csi@231.5K": float("nan")}},
            "persistence": {"+20min": {"csi@219K": 0.3}},
        },
    )
    c = write_run(tmp_path, "C", {"unet": {"+20min": {"csi@219K": 0.2}}})
    out = tmp_path / "compare.md"

    result = compare(a, b, c, "--out-md", out)

    assert result.returncode == 0, result.stderr
    report = out.read_text(encoding="utf-8")
    assert "| BT threshold (K) | Lead (min) | A | B | C | Persistence (A) | Persistence (B) |" in report
    assert "| 231.5 | +10 | 0.500 |  |  | 0.400 |  |" in report
    assert "| 231.5 | +20 |  |  |  |  |  |" in report
    assert "| 219 | +20 |  | 0.000 | 0.200 |  | 0.300 |" in report
    assert "Blank CSI cells" in report
    assert "Optical flow" not in report


def test_uses_requested_split_and_omits_unchanged_settings(tmp_path):
    run = write_run(
        tmp_path,
        "A",
        {"unet": {"+10min": {"csi@235K": 0.4}}},
        val={"unet": {"+10min": {"csi@235K": 0.6}}},
        config={"ml": {"input_steps": 4}},
    )
    out = tmp_path / "compare.md"

    result = compare(run, "--out-md", out, "--split", "val")

    assert result.returncode == 0, result.stderr
    report = out.read_text(encoding="utf-8")
    assert "val" in report
    assert "| 235 | +10 | 0.600 |" in report
    assert "ml.input_steps" not in report


@pytest.mark.parametrize(
    ("metrics_exists", "split", "error"),
    [(False, "test", "metrics.json"), (True, "val", "split 'val'")],
)
def test_rejects_missing_input(tmp_path, metrics_exists, split, error):
    run = tmp_path / "incomplete"
    if metrics_exists:
        write_run(tmp_path, run.name, {"unet": {"+10min": {"csi@235K": 0.5}}})
    else:
        run.mkdir()
    out = tmp_path / "compare.md"

    result = compare(run, "--out-md", out, "--split", split)

    assert result.returncode == 2, result.stderr
    assert run.name in result.stderr and error in result.stderr
    assert not out.exists()


@pytest.mark.parametrize("existing", ["markdown", "png"])
def test_existing_output_requires_overwrite(tmp_path, existing):
    run = write_run(tmp_path, "A", {"unet": {"+10min": {"csi@235K": 0.4567}}})
    md, png = tmp_path / "compare.md", tmp_path / "compare.png"
    existing_path, new_path = (md, png) if existing == "markdown" else (png, md)
    existing_path.write_bytes(b"keep this output")

    result = compare(run, "--out-md", md, "--out-png", png)

    assert result.returncode == 2, result.stderr
    assert existing_path.name in result.stderr and "--overwrite" in result.stderr
    assert existing_path.read_bytes() == b"keep this output"
    assert not new_path.exists()

    result = compare(run, "--out-md", md, "--out-png", png, "--overwrite")

    assert result.returncode == 0, result.stderr
    assert "| 235 | +10 | 0.457 |" in md.read_text(encoding="utf-8")
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_writes_png_with_multiple_thresholds(tmp_path):
    a = write_run(
        tmp_path,
        "A",
        {
            "unet": {"+10min": {"csi@235K": 0.4, "csi@220K": 0.2}},
            "optical_flow": {"+10min": {"csi@235K": 0.3}},
        },
    )
    b = write_run(tmp_path, "B", {"unet": {"+20min": {"csi@235K": 0.2, "csi@220K": 0.1}}})
    md, png = tmp_path / "compare.md", tmp_path / "compare.png"

    result = compare(a, b, "--out-md", md, "--out-png", png)

    assert result.returncode == 0, result.stderr
    assert md.is_file()
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_overwrite_keeps_outputs_when_png_cannot_be_written(tmp_path, monkeypatch):
    run = write_run(tmp_path, "A", {"unet": {"+10min": {"csi@235K": 0.5}}})
    md, png = tmp_path / "compare.md", tmp_path / "compare.png"
    md.write_bytes(b"previous Markdown")
    png.mkdir()  # A file cannot replace this directory.
    monkeypatch.setattr(compare_runs, "render_png", lambda *args: b"new PNG")

    with pytest.raises(SystemExit) as error:
        compare_runs.main([str(run), "--out-md", str(md), "--out-png", str(png), "--overwrite"])

    assert error.value.code == 2
    assert md.read_bytes() == b"previous Markdown"
    assert set(tmp_path.iterdir()) == {run, md, png}


def test_same_name_runs_use_distinct_labels(tmp_path, monkeypatch):
    axes = pytest.importorskip("matplotlib.axes")
    legend = axes.Axes.legend
    legend_labels = []

    def collect_legend(ax, *args, **kwargs):
        result = legend(ax, *args, **kwargs)
        legend_labels.extend(label.get_text() for label in result.get_texts())
        return result

    monkeypatch.setattr(axes.Axes, "legend", collect_legend)
    dirs = [tmp_path / "a", tmp_path / "b"]
    for directory in dirs:
        directory.mkdir()
    scores = {"unet": {"+10min": {"csi@235K": 0.5}}}
    a, b = [write_run(directory, "run", scores, seed=i) for i, directory in enumerate(dirs)]
    md, png = tmp_path / "compare.md", tmp_path / "compare.png"

    compare_runs.main([str(a), str(b), "--out-md", str(md), "--out-png", str(png)])

    report = md.read_text(encoding="utf-8")
    assert "| BT threshold (K) | Lead (min) | a/run | b/run |" in report
    assert "| Setting | a/run | b/run |" in report
    assert legend_labels == ["a/run", "b/run"]
