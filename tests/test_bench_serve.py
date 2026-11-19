"""Exercise the serving benchmark CLI against the real app on a tiny grid."""

import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from stormcast.config import load_config

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]


def test_bench_serve_writes_latency_report(tmp_path):
    out = tmp_path / "bench.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "bench_serve.py"),
        "--grid",
        "16",
        "--runs",
        "2",
        "--warmup",
        "1",
        "--threads",
        "2",
        "--out",
        str(out),
    ]
    first = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert first.returncode == 0, first.stderr

    original = out.read_text(encoding="utf-8")
    report = json.loads(original)
    assert report["note"] == "random-initialised weights, latency only; no skill claim"
    assert report["python_version"] == platform.python_version()
    assert report["torch_version"] == torch.__version__
    assert report["cpu"] is None or isinstance(report["cpu"], str)
    assert (report["runs"], report["warmup"], report["threads"]) == (2, 1, 2)

    config = load_config(ROOT / "configs" / "default.yaml")
    assert report["config"] == {
        "grid_size": 16,
        "resolution_m": config.grid.resolution_m,
        "bands": list(config.himawari.bands),
        "target_band": config.ml.target_band,
        "bt_dtype": "float32",
        "input_steps": config.ml.input_steps,
        "lead_steps": config.ml.lead_steps,
        "base_channels": config.ml.base_channels,
        "seed": config.ml.seed,
    }
    endpoints = report["endpoints"]
    assert set(endpoints) == {"/v1/forecast", "/v1/forecast.png"}
    for endpoint in endpoints.values():
        samples = endpoint["samples_ms"]
        assert len(samples) == 2
        assert all(math.isfinite(sample) and sample > 0 for sample in samples)
        low, high = sorted(samples)
        assert endpoint["min_ms"] == low
        assert endpoint["max_ms"] == high
        assert endpoint["p50_ms"] == pytest.approx(low + (high - low) * 0.50)
        assert endpoint["p95_ms"] == pytest.approx(low + (high - low) * 0.95)

    refused = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert refused.returncode == 2, refused.stderr
    assert "--overwrite" in refused.stderr
    assert out.read_text(encoding="utf-8") == original

    out.write_text("existing content", encoding="utf-8")
    overwritten = subprocess.run([*command, "--overwrite"], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert overwritten.returncode == 0, overwritten.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["note"] == report["note"]
