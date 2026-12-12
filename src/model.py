# SPDX-FileCopyrightText: Shankar Tikaram
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared settings for the local Ultralytics workflows."""

import os
import tempfile
from pathlib import Path

from src.dataset import ROOT, dataset_config

RUNS_DIR = ROOT / "runs"


def new_run_directory(prefix: str) -> Path:
    """Reserve a unique output directory before passing it to Ultralytics."""
    RUNS_DIR.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=RUNS_DIR))


def load_model(weights: Path, *, thermal: bool = True):
    """Load an explicit local checkpoint and optionally check the class map."""
    if weights.suffix.lower() != ".pt" or not weights.is_file():
        raise ValueError(f"Expected an existing local .pt checkpoint: {weights}")

    config_directory = Path(
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "private" / "ultralytics"))
    ).expanduser()
    config_directory.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    model = YOLO(str(weights.resolve()), task="detect")
    if thermal:
        expected_names = dict(enumerate(dataset_config()["names"]))
        if model.names != expected_names:
            raise ValueError("Expected thermal checkpoint classes 0: dog and 1: person")
    return model
