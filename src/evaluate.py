# SPDX-FileCopyrightText: Shankar Tikaram
# SPDX-License-Identifier: AGPL-3.0-only

"""Evaluate trusted thermal weights using Ultralytics detection validation."""

import argparse
import json
from pathlib import Path

from src.dataset import DEFAULT_DATASET, dataset_config, write_ultralytics_yaml
from src.model import load_model, new_run_directory


def metric_summary(metrics, names: list[str]) -> dict:
    """Serialize box metrics by class ID, including any class without annotations."""
    box = metrics.box
    by_id = {}
    for index, class_id in enumerate(box.ap_class_index):
        precision, recall, ap50, ap50_95 = box.class_result(index)
        by_id[int(class_id)] = {
            "precision": float(precision),
            "recall": float(recall),
            "ap50": float(ap50),
            "ap50_95": float(ap50_95),
        }
    return {
        "mean_precision": float(box.mp),
        "mean_recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class": [
            {"id": class_id, "name": name, "metrics": by_id.get(class_id)}
            for class_id, name in enumerate(names)
        ],
    }


def main(argv: list[str] | None = None) -> None:
    """Run the validator and write a distinct JSON report for this run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--weights", type=Path, required=True, help="Trusted local thermal best.pt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    try:
        config = dataset_config()
        run = new_run_directory(f"evaluate-{args.split}")
        data_yaml = run / "data.yaml"
        write_ultralytics_yaml(args.dataset, data_yaml)
        model = load_model(args.weights)
        metrics = model.val(
            data=str(data_yaml),
            split=args.split,
            imgsz=config["image_size"],
            device=args.device,
            workers=0,
            project=str(run.parent),
            name=run.name,
            exist_ok=True,
            plots=True,
        )
        report = {"split": args.split, "weights": args.weights.name}
        report.update(metric_summary(metrics, config["names"]))
        target = Path(metrics.save_dir) / "metrics.json"
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Evaluation error: {exc}\n")
    print(f"Metrics written to {target}")


if __name__ == "__main__":
    main()
