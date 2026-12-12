# SPDX-FileCopyrightText: Shankar Tikaram
# SPDX-License-Identifier: AGPL-3.0-only

"""Save detections for one local thermal image."""

import argparse
from pathlib import Path

from src.dataset import IMAGE_SUFFIXES, dataset_config
from src.model import load_model, new_run_directory


def main(argv: list[str] | None = None) -> None:
    """Predict and save an annotated image using a trusted thermal checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Trusted local thermal best.pt")
    parser.add_argument("--source", type=Path, required=True, help="Local JPG, JPEG, or PNG image")
    parser.add_argument("--confidence", type=float, default=0.30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if not args.source.is_file() or args.source.suffix.lower() not in IMAGE_SUFFIXES:
        parser.error("--source must be an existing JPG, JPEG, or PNG image")
    try:
        model = load_model(args.weights)
        run = new_run_directory("predict")
        model.predict(
            source=str(args.source.resolve()),
            conf=args.confidence,
            imgsz=dataset_config()["image_size"],
            device=args.device,
            save=True,
            project=str(run.parent),
            name=run.name,
            exist_ok=True,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Prediction error: {exc}\n")


if __name__ == "__main__":
    main()
