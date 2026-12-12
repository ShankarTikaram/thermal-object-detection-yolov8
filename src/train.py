# SPDX-FileCopyrightText: Shankar Tikaram
# SPDX-License-Identifier: AGPL-3.0-only

"""Run optional YOLOv8s transfer learning with an existing local checkpoint."""

import argparse
import logging
import tomllib
from pathlib import Path

from src.dataset import DEFAULT_DATASET, ROOT, write_ultralytics_yaml
from src.model import load_model, new_run_directory


def main(argv: list[str] | None = None) -> None:
    """Read the training defaults and train only when explicitly invoked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--weights", type=Path, required=True, help="Trusted local yolov8s.pt")
    parser.add_argument("--device", help="Override the configured device, for example cpu or 0")
    parser.add_argument("--batch", type=int, help="Override the configured batch size")
    args = parser.parse_args(argv)
    if args.batch is not None and args.batch < 1:
        parser.error("--batch must be a positive integer")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        with (ROOT / "configs" / "train.toml").open("rb") as stream:
            config = tomllib.load(stream)
        if args.device is not None:
            config["device"] = args.device
        if args.batch is not None:
            config["batch"] = args.batch
        run = new_run_directory("train")
        data_yaml = run / "data.yaml"
        write_ultralytics_yaml(args.dataset, data_yaml)
        model = load_model(args.weights, thermal=False)
        logging.info("Training with %s on %s", args.weights.name, config["device"])
        model.train(
            data=str(data_yaml),
            project=str(run.parent),
            name=run.name,
            exist_ok=True,
            plots=True,
            **config,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Training error: {exc}\n")


if __name__ == "__main__":
    main()
