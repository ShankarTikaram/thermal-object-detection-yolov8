# SPDX-FileCopyrightText: Shankar Tikaram
# SPDX-License-Identifier: AGPL-3.0-only

"""Exercise project workflows without training or loading any checkpoint."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from src import dataset, evaluate, model, predict, train


class DatasetWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "source export"
        self.data_dir = self.root / "data"
        self.staged = self.data_dir / "staged export"
        for split in ("train", "valid", "test"):
            folder = self.source / split
            (folder / "images").mkdir(parents=True)
            (folder / "labels").mkdir()
            Image.new("RGB", (416, 416)).save(folder / "images" / "sample.jpg")
            label = "" if split == "test" else "1 0.5 0.5 0.2 0.2\n"
            (folder / "labels" / "sample.txt").write_text(label, encoding="utf-8")

    def test_validate_counts_background_and_class_ids(self):
        summary = dataset.validate_dataset(self.source)
        self.assertEqual(summary["train"]["instances"], {"dog": 0, "person": 1})
        self.assertEqual(summary["val"]["images"], 1)
        self.assertEqual(summary["test"]["background_images"], 1)

    def test_missing_label_reports_pairing(self):
        (self.source / "valid" / "labels" / "sample.txt").unlink()
        with self.assertRaisesRegex(ValueError, "label pairing failed"):
            dataset.validate_dataset(self.source)

    def test_invalid_box_reports_file_and_row(self):
        label = self.source / "train" / "labels" / "sample.txt"
        for bad_label in ("2 0.5 0.5 0.2 0.2", "0 0.05 0.5 0.3 0.2", "0 nan 0.5 0.2 0.2"):
            with self.subTest(label=bad_label):
                label.write_text(bad_label, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "sample.txt:1"):
                    dataset.validate_dataset(self.source)

    def test_stage_leaves_source_untouched_and_writes_portable_split_mapping(self):
        before = {
            path.relative_to(self.source): path.read_bytes()
            for path in self.source.rglob("*")
            if path.is_file()
        }
        target = self.root / "dataset.yaml"
        with patch.object(dataset, "DATA_DIR", self.data_dir):
            dataset.stage_dataset(self.source, dataset.staged_destination(self.staged))
            dataset.write_ultralytics_yaml(self.staged, target)
            with self.assertRaisesRegex(ValueError, "workspace data"):
                dataset.write_ultralytics_yaml(self.source, target)

        self.assertEqual(
            json.loads(target.read_text(encoding="utf-8")),
            {
                "path": self.staged.as_posix(),
                "names": ["dog", "person"],
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
            },
        )
        with self.assertRaises(FileExistsError):
            dataset.stage_dataset(self.source, self.staged)
        for relative, content in before.items():
            self.assertEqual((self.source / relative).read_bytes(), content)
            self.assertEqual((self.staged / relative).read_bytes(), content)
        self.assertFalse((self.staged / "data.yaml").exists())


class EvaluationTests(unittest.TestCase):
    def test_metric_summary_maps_class_ids_when_one_class_is_absent(self):
        box = SimpleNamespace(
            ap_class_index=[1],
            class_result=lambda index: (0.7, 0.6, 0.8, 0.5),
            mp=0.7,
            mr=0.6,
            map50=0.8,
            map=0.5,
        )
        report = evaluate.metric_summary(SimpleNamespace(box=box), ["dog", "person"])
        self.assertIsNone(report["per_class"][0]["metrics"])
        self.assertEqual(report["per_class"][1]["metrics"]["ap50_95"], 0.5)
        self.assertEqual(report["map50"], 0.8)

    def test_cli_writes_new_result_to_validator_run_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            runs = Path(temporary)
            run = runs / "evaluate-test"
            run.mkdir()
            box = SimpleNamespace(ap_class_index=[], mp=0, mr=0, map50=0, map=0)
            metrics = SimpleNamespace(box=box, save_dir=run)
            with (
                patch.object(evaluate, "new_run_directory", return_value=run),
                patch.object(evaluate, "write_ultralytics_yaml") as write_yaml,
                patch.object(evaluate, "load_model") as load,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                load.return_value.val.return_value = metrics
                evaluate.main(["--weights", "best.pt"])
            options = load.return_value.val.call_args.kwargs
            self.assertEqual(options["split"], "test")
            self.assertTrue(options["plots"])
            self.assertEqual(Path(options["data"]), write_yaml.call_args.args[1])
            report = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["weights"], "best.pt")


class CLITests(unittest.TestCase):
    def test_workflow_help(self):
        for module in ("dataset", "train", "evaluate", "predict"):
            with self.subTest(module=module):
                run = subprocess.run(
                    [sys.executable, "-B", "-m", f"src.{module}", "--help"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("usage:", run.stdout)

    def test_prediction_rejects_invalid_confidence_before_loading(self):
        run = subprocess.run(
            [sys.executable, "-B", "-m", "src.predict", "--weights", "missing.pt",
             "--source", "missing.jpg", "--confidence", "1.5"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("--confidence must be between 0 and 1", run.stderr)


class ModelWorkflowTests(unittest.TestCase):
    def test_missing_local_weights_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "existing local .pt"):
                model.load_model(Path(temporary) / "yolov8s.pt")

    def test_creates_ultralytics_config_parent_before_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "placeholder.pt"
            checkpoint.touch()
            checkpoint_model = SimpleNamespace(names={0: "dog", 1: "person"})
            package = SimpleNamespace(YOLO=Mock(return_value=checkpoint_model))
            with (
                patch.object(model, "ROOT", root),
                patch.dict(model.os.environ),
                patch.dict(sys.modules, {"ultralytics": package}),
            ):
                model.os.environ.pop("YOLO_CONFIG_DIR", None)
                model.load_model(checkpoint)
                config_directory = Path(model.os.environ["YOLO_CONFIG_DIR"])
                self.assertEqual(config_directory, root / "private" / "ultralytics")
                self.assertTrue(config_directory.is_dir())
            package.YOLO.assert_called_once_with(str(checkpoint.resolve()), task="detect")

    def test_run_directories_are_reserved_independently(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(model, "RUNS_DIR", Path(temporary) / "runs"):
                first = model.new_run_directory("predict")
                second = model.new_run_directory("predict")
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())

    def test_training_passes_device_and_batch_overrides(self):
        run = Path("runs/train-test")
        with (
            patch.object(train, "new_run_directory", return_value=run),
            patch.object(train, "write_ultralytics_yaml"),
            patch.object(train, "load_model") as load,
        ):
            train.main(["--weights", "yolov8s.pt", "--batch", "2", "--device", "cpu"])
        load.assert_called_once_with(Path("yolov8s.pt"), thermal=False)
        options = load.return_value.train.call_args.kwargs
        self.assertEqual(options["batch"], 2)
        self.assertEqual(options["device"], "cpu")
        self.assertEqual(options["workers"], 0)
        self.assertEqual(options["data"], str(run / "data.yaml"))

    def test_prediction_passes_local_source_and_confidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            photo = Path(temporary) / "example.jpg"
            photo.touch()
            run = Path(temporary) / "runs" / "predict-test"
            with (
                patch.object(predict, "new_run_directory", return_value=run),
                patch.object(predict, "load_model") as load,
            ):
                predict.main(["--weights", "best.pt", "--source", str(photo), "--confidence", "0.42"])
            options = load.return_value.predict.call_args.kwargs
            self.assertEqual(Path(options["source"]), photo.resolve())
            self.assertEqual(options["conf"], 0.42)
            self.assertTrue(options["save"])


if __name__ == "__main__":
    unittest.main()
