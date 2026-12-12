# SPDX-FileCopyrightText: Shankar Tikaram
# SPDX-License-Identifier: AGPL-3.0-only

"""Validate a Roboflow export or stage a writable copy for Ultralytics."""

import argparse
import json
import shutil
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_DATASET = DATA_DIR / "thermal-dogs-and-people"
DATA_CONFIG = ROOT / "configs" / "data.toml"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def dataset_config() -> dict:
    """Read the class order, image size, and split layout."""
    with DATA_CONFIG.open("rb") as stream:
        return tomllib.load(stream)


def split_files(root: Path, folder: str, suffixes: set[str]) -> dict[str, Path]:
    """Index files by stem and reject ambiguous labels or images."""
    files = {}
    for entry in sorted((root / folder).iterdir()):
        if entry.is_file() and entry.suffix.lower() in suffixes:
            if entry.stem in files:
                raise ValueError(f"{root / folder}: duplicate stem {entry.stem!r}")
            files[entry.stem] = entry
    return files


def read_labels(label: Path, class_count: int) -> list[int]:
    """Return class IDs after checking normalized YOLO detection boxes."""
    classes = []
    for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_id, x, y, width, height = line.split()
            class_id = int(class_id)
            x, y, width, height = map(float, (x, y, width, height))
        except ValueError as exc:
            raise ValueError(f"{label}:{line_number}: expected class x y width height") from exc
        bounds = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
        if (
            not 0 <= class_id < class_count
            or not (0 < width <= 1 and 0 < height <= 1)
            or not all(-0.00002 <= edge <= 1.00002 for edge in bounds)
            or not (0 <= x <= 1 and 0 <= y <= 1)
        ):
            raise ValueError(f"{label}:{line_number}: invalid class ID or box coordinates")
        classes.append(class_id)
    return classes


def validate_dataset(root: Path) -> dict:
    """Check all splits and count images, empty labels and class instances."""
    from PIL import Image

    config = dataset_config()
    names = config["names"]
    expected_size = (config["image_size"],) * 2
    summary = {}
    for split, folder in config["splits"].items():
        images = split_files(root / folder, "images", IMAGE_SUFFIXES)
        labels = split_files(root / folder, "labels", {".txt"})
        if not images:
            raise ValueError(f"{root / folder}: no supported images found")
        if images.keys() != labels.keys():
            missing = sorted(images.keys() - labels.keys())[:3]
            orphaned = sorted(labels.keys() - images.keys())[:3]
            raise ValueError(f"{split}: label pairing failed (missing={missing}, orphaned={orphaned})")
        counts = dict.fromkeys(names, 0)
        backgrounds = 0
        for stem, image_path in images.items():
            with Image.open(image_path) as image:
                if image.size != expected_size:
                    raise ValueError(f"{image_path}: expected {expected_size}, found {image.size}")
                image.load()
            classes = read_labels(labels[stem], len(names))
            backgrounds += not classes
            for class_id in classes:
                counts[names[class_id]] += 1
        summary[split] = {"images": len(images), "background_images": backgrounds, "instances": counts}
    return summary


def stage_dataset(source: Path, destination: Path) -> dict:
    """Copy the validated export without modifying it or replacing a prior copy."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("The destination must be outside the source dataset")
    summary = validate_dataset(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=destination.parent) as temp:
        copy = Path(temp) / "dataset"
        for folder in dataset_config()["splits"].values():
            for kind, suffixes in (("images", IMAGE_SUFFIXES), ("labels", {".txt"})):
                target = copy / folder / kind
                target.mkdir(parents=True)
                for entry in split_files(source / folder, kind, suffixes).values():
                    shutil.copyfile(entry, target / entry.name)
        copy.rename(destination)
    return summary


def staged_destination(path: Path) -> Path:
    """Resolve a path under the workspace data directory for model workflows."""
    data_root = DATA_DIR.resolve()
    path = path.resolve()
    if data_root != DATA_DIR or path == data_root or not path.is_relative_to(data_root):
        raise ValueError("Use a staged dataset inside the workspace data/ directory")
    return path


def write_ultralytics_yaml(root: Path, target: Path) -> None:
    """Write a YAML-compatible JSON file with an explicit dataset root."""
    root = staged_destination(root)
    config = dataset_config()
    for folder in config["splits"].values():
        split = root / folder
        for kind in ("images", "labels"):
            directory = split / kind
            if not directory.is_dir():
                raise FileNotFoundError(f"Dataset directory missing: {directory}")
            paths = [directory, *directory.iterdir()]
            if any(not entry.resolve().is_relative_to(root) for entry in paths):
                raise ValueError(f"Dataset contains a link outside the staged copy: {directory}")
    yaml_data = {"path": root.as_posix(), "names": config["names"]}
    yaml_data.update({split: f"{folder}/images" for split, folder in config["splits"].items()})
    target.write_text(json.dumps(yaml_data, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Run dataset validation or staging from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "stage"))
    parser.add_argument("--source", type=Path, required=True, help="Local YOLOv8 export directory")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DATASET, help="Staged copy inside data/")
    args = parser.parse_args(argv)
    try:
        if args.action == "stage":
            summary = stage_dataset(args.source, staged_destination(args.destination))
        else:
            summary = validate_dataset(args.source)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset error: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
