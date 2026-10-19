"""Labelled analytic fixtures for optional-test training; no EM claims or CST."""

import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from linux_mfsnn_trainer.pipeline import inspect_model_checkpoint, load_model, train_campaign
from shared.config import DEFAULT_CONFIG, initialize_workspace
from windows_cst_runner.wsl_trainer import validate_training_datasets


class TestInternalValidationTraining(unittest.TestCase):
    def fixture(self, directory, independent_test=False):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["project"]["workspace"] = directory
        config["antenna"] = {
            "name": "analytic_training_fixture_not_cst",
            "variables": {"x": {"bounds": [0., 1.]}}, "fixed": {},
        }
        config["evaluation"]["independent_test_required"] = independent_test
        config["sampling"].update(lf_designs=60, hf_designs=20, test_designs=2 if independent_test else 0)
        config["frequency"].update(start_ghz=3.1, stop_ghz=10.6, export_points=7, training_points=5)
        config["training"].update(lf_hidden=[4], hf_hidden=[4], lf_epochs=2, hf_epochs=2, patience=2)
        layout = initialize_workspace(config)
        frequency = np.linspace(3.1, 10.6, 7)
        datasets = [("lf", np.linspace(.01, .60, 60)), ("hf", np.linspace(.65, .84, 20))]
        if independent_test:
            datasets.append(("test", [.90, .95]))
        for label, coordinates in datasets:
            frames = []
            for index, x in enumerate(coordinates):
                frames.append(pd.DataFrame({
                    "design_id": f"fixture_{label}_{index}", "x": x, "frequency": frequency,
                    "ReS11": .15 + .03*x + .01*np.cos(frequency),
                    "ImS11": .02*np.sin(frequency) + (.01 if label != "lf" else 0.),
                }))
            pd.concat(frames, ignore_index=True).to_csv(layout["datasets"] / f"{label}_dataset.csv", index=False)
        return config, layout

    def train_fixture(self, config):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with patch("linux_mfsnn_trainer.pipeline.choose_device", return_value=torch.device("cpu")), \
                    patch("linux_mfsnn_trainer.pipeline.plot_training_history"), \
                    patch("linux_mfsnn_trainer.pipeline.plot_prediction_curve",
                          side_effect=lambda frame, _prediction, _path, **_kwargs: frame.design_id.iloc[0]) as plot, \
                    redirect_stdout(io.StringIO()):
                metrics = train_campaign(config)
                if not config.get("evaluation", {}).get("independent_test_required", True):
                    self.assertEqual(plot.call_args.kwargs["title_prefix"],
                                     "Internal HF validation (used for early stopping)")
                else:
                    self.assertNotIn("title_prefix", plot.call_args.kwargs)
                return metrics
        finally:
            torch.set_num_threads(old_threads)

    def test_cpu_training_without_test_uses_grouped_internal_validation_only(self):
        with tempfile.TemporaryDirectory() as directory:
            config, layout = self.fixture(directory)
            self.assertEqual(validate_training_datasets(config, layout["datasets"]),
                             {"lf_dataset.csv": 60, "hf_dataset.csv": 20})
            metrics = self.train_fixture(config)
            self.assertEqual(metrics["evaluation_mode"], "internal_validation_only")
            self.assertFalse(metrics["independent_test_performed"])
            self.assertFalse(metrics["independent_accuracy_certified"])
            self.assertEqual((metrics["test_designs"], metrics["test_rows"]), (0, 0))
            self.assertEqual((metrics["lf_train_designs"], metrics["lf_validation_designs"]), (51, 9))
            self.assertEqual((metrics["hf_train_designs"], metrics["hf_validation_designs"]), (17, 3))
            self.assertEqual((metrics["evaluation_designs"], metrics["evaluation_rows"]), (3, 21))
            self.assertTrue(np.isfinite(metrics["rmse"]))
            self.assertFalse((layout["datasets"] / "test_dataset.csv").exists())
            self.assertFalse((layout["training"] / "test_predictions.csv").exists())
            predictions = pd.read_csv(layout["training"] / "internal_validation_predictions.csv")
            model_path = layout["training"] / "mfsnn_model.pt"
            model, checkpoint, _ = load_model(model_path, torch.device("cpu"))
            self.assertFalse(any(parameter.requires_grad for parameter in model.lfnn.parameters()))
            self.assertEqual(set(checkpoint["dataset_versions"]), {"lf_dataset.csv", "hf_dataset.csv"})
            for filename, digest in checkpoint["dataset_versions"].items():
                self.assertEqual(digest, hashlib.sha256((layout["datasets"] / filename).read_bytes()).hexdigest())
            self.assertEqual(checkpoint["evaluation"]["mode"], "internal_validation_only")
            self.assertFalse(checkpoint["evaluation"]["independent_test_performed"])
            splits = checkpoint["design_splits"]
            self.assertEqual(set(predictions.design_id), set(splits["hf_validation"]))
            self.assertFalse(set(predictions.design_id) & set(splits["hf_train"]))
            report = (layout["training"] / "report.html").read_text(encoding="utf-8")
            self.assertIn("内部验证", report)
            self.assertIn("未进行独立测试", report)
            self.assertIn("internal_validation_curves.png", report)
            saved_metrics = json.loads((layout["training"] / "metrics.json").read_text())
            self.assertEqual(saved_metrics["evaluation_mode"], "internal_validation_only")
            # Stale neighboring test data must not change a checkpoint's provenance.
            (layout["datasets"] / "test_dataset.csv").write_text("corrupt stale file; never read")
            original_read_csv = pd.read_csv
            def read_without_test(path, *args, **kwargs):
                self.assertNotEqual(Path(path).name, "test_dataset.csv")
                return original_read_csv(path, *args, **kwargs)
            with patch("pandas.read_csv", side_effect=read_without_test):
                metadata = inspect_model_checkpoint(model_path)
                validated = validate_training_datasets(config, layout["datasets"])
            self.assertEqual(metadata["training_summary"]["test_designs"], 0)
            self.assertEqual(metadata["evaluation"]["mode"], "internal_validation_only")
            self.assertNotIn("test_dataset.csv", validated)

    def test_internal_mode_never_reads_even_a_present_test_file(self):
        with tempfile.TemporaryDirectory() as directory:
            config, layout = self.fixture(directory)
            (layout["datasets"] / "test_dataset.csv").write_text("corrupt stale file; never read")
            original_read_csv = pd.read_csv
            def read_without_test(path, *args, **kwargs):
                self.assertNotEqual(Path(path).name, "test_dataset.csv")
                return original_read_csv(path, *args, **kwargs)
            with patch("pandas.read_csv", side_effect=read_without_test):
                metrics = self.train_fixture(config)
            self.assertFalse(metrics["independent_test_performed"])

    def test_default_mode_still_requires_test_for_training_and_package_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            config, layout = self.fixture(directory)
            config.pop("evaluation")
            config["sampling"]["test_designs"] = 2
            with self.assertRaisesRegex(FileNotFoundError, "test_dataset.csv"):
                train_campaign(config)
            with self.assertRaisesRegex(FileNotFoundError, "test_dataset.csv"):
                validate_training_datasets(config, layout["datasets"])

    def test_default_mode_keeps_test_outputs_and_count(self):
        with tempfile.TemporaryDirectory() as directory:
            config, layout = self.fixture(directory, independent_test=True)
            config.pop("evaluation")
            metrics = self.train_fixture(config)
            self.assertEqual(metrics["evaluation_mode"], "independent_test")
            self.assertTrue(metrics["independent_test_performed"])
            self.assertEqual((metrics["test_designs"], metrics["test_rows"]), (2, 14))
            self.assertTrue((layout["training"] / "test_predictions.csv").is_file())
            self.assertFalse((layout["training"] / "internal_validation_predictions.csv").exists())
            checkpoint = torch.load(layout["training"] / "mfsnn_model.pt", map_location="cpu", weights_only=False)
            self.assertEqual(set(checkpoint["dataset_versions"]),
                             {"lf_dataset.csv", "hf_dataset.csv", "test_dataset.csv"})


if __name__ == "__main__":
    unittest.main()
