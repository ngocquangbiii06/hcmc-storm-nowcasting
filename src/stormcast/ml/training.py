"""Reproducibility artifacts shared by the trainers."""

from __future__ import annotations

import random
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from stormcast.config import Config


def start_run(cfg: Config, prefix: str = "") -> Path:
    seed = cfg.ml.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    timestamp = datetime.now()
    run_dir = Path(cfg.ml.output_dir) / f"{prefix}{timestamp:%Y%m%d-%H%M%S}"
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError:
        run_dir = run_dir.with_name(f"{run_dir.name}-{timestamp:%f}")
        run_dir.mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")
    return run_dir


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def run_metadata(bands: list[str], windows: dict[str, int], mean: np.ndarray, std: np.ndarray, seed: int) -> dict:
    return {
        "bands": bands,
        "windows": windows,
        "band_mean": mean.tolist(),
        "band_std": std.tolist(),
        "git_commit": git_commit(),
        "torch_version": str(torch.__version__),
        "seed": seed,
    }
