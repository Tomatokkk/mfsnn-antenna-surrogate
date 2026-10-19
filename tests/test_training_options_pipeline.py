"""Training option/provenance tests use small labelled analytic data, never CST."""

import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from linux_mfsnn_trainer.pipeline import (
    MODEL_OPTION_DEFAULTS, build_hf_curve_context, curve_quality_metrics, inspect_model_checkpoint, load_model,
    train_campaign,
)
from mfsnn.models import MFSNN
from mfsnn.data import StandardScaler
from shared.config import DEFAULT_CONFIG, initialize_workspace, validate_config


class TestTrainingOptionValidation(unittest.TestCase):
    def test_legacy_settings_and_optional_settings_are_valid(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        before = copy.deepcopy(config)
        validate_config(config)
        self.assertEqual(config, before)
        config["training"].update(
            activation="leaky_relu", negative_slope=.05, initialization="xavier",
            lr_scheduler_patience=10, lr_scheduler_factor=.5, min_learning_rate=1e-6,
            min_epochs=50, lbfgs_max_iter=10, lbfgs_history_size=20, lbfgs_learning_rate=.5,
        )
        validate_config(config)

    def test_bad_optional_values_fail_before_training(self):
        for key, bad_values in {
            "activation": ["relu", False, []], "initialization": ["kaiming", None, []],
            "negative_slope": [-.1, float("nan"), float("inf"), True, "0.1"],
            "lr_scheduler_factor": [0, 1, 1.1, float("nan"), False],
            "min_learning_rate": [0, -.1, float("inf")],
            "lbfgs_learning_rate": [0, float("nan")],
            "lr_scheduler_patience": [-1, .5, True], "min_epochs": [-1, True],
            "lbfgs_max_iter": [-1, 2.5], "lbfgs_history_size": [0, -1, True],
            "hf_band_peak_weight": [-1, True, float("nan"), float("inf"), "1"],
            "hf_peak_db_scale": [0, -.1, False, float("nan"), float("inf")],
            "frequency_features": [True, "0.25", [True], [0], [-1], [float("nan")], [float("inf")]],
        }.items():
            for bad in bad_values:
                with self.subTest(key=key, bad=bad):
                    config = copy.deepcopy(DEFAULT_CONFIG)
                    config["training"][key] = bad
                    with self.assertRaisesRegex(ValueError, key):
                        validate_config(config)


class TestTrainingOptionsPipeline(unittest.TestCase):
    def fixture(self, directory):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["project"]["workspace"] = directory
        config["antenna"] = {
            "name": "analytic_fixture_not_em", "variables": {"x": {"bounds": [0., 1.]}}, "fixed": {},
        }
        config["sampling"].update(lf_designs=12, hf_designs=6, test_designs=0)
        config["evaluation"]["independent_test_required"] = False
        config["frequency"].update(start_ghz=3.1, stop_ghz=10.6, export_points=9, training_points=5)
        config["training"].update(
            lf_hidden=[5], hf_hidden=[5], lf_epochs=2, hf_epochs=2, patience=2,
            activation="leaky_relu", negative_slope=.05, initialization="xavier",
            lr_scheduler_patience=1, lbfgs_max_iter=1,
        )
        layout = initialize_workspace(config)
        for fidelity, count in (("lf", 12), ("hf", 6)):
            frames = []
            for index, x in enumerate(np.linspace(.05, .95, count)):
                frequencies = np.linspace(3.1, 10.6, 9)
                frames.append(pd.DataFrame({
                    "design_id": f"analytic_{fidelity}_{index}", "x": x,
                    "frequency": frequencies,
                    "ReS11": .15 + .04 * x + .01 * np.cos(frequencies),
                    "ImS11": .02 * np.sin(frequencies) + (.01 if fidelity == "hf" else 0),
                }))
            pd.concat(frames, ignore_index=True).to_csv(layout["datasets"] / f"{fidelity}_dataset.csv", index=False)
        return config, layout

    def test_option_roundtrip_history_and_full_native_curve_diagnostics(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                config, layout = self.fixture(directory)
                with patch("linux_mfsnn_trainer.pipeline.choose_device", return_value=torch.device("cpu")), \
                        patch("linux_mfsnn_trainer.pipeline.plot_training_history"), \
                        patch("linux_mfsnn_trainer.pipeline.plot_prediction_curve",
                              side_effect=lambda frame, *_args, **_kwargs: frame.design_id.iloc[0]), \
                        redirect_stdout(io.StringIO()):
                    train_campaign(config)
                path = layout["training"] / "mfsnn_model.pt"
                model, checkpoint, _ = load_model(path, torch.device("cpu"))
                expected_options = {"activation": "leaky_relu", "negative_slope": .05, "initialization": "xavier", "frequency_features": []}
                self.assertEqual(checkpoint["model_options"], expected_options)
                self.assertEqual(checkpoint["training_settings"]["lbfgs_max_iter"], 1)
                self.assertEqual(checkpoint["training_settings"]["min_learning_rate"], 1e-6)
                self.assertTrue(any(isinstance(layer, torch.nn.LeakyReLU) for layer in model.modules()))
                reference = MFSNN(input_dim=2, lf_hidden=[5], hf_hidden=[5], **expected_options)
                reference.load_state_dict(checkpoint["model_state_dict"])
                reference.freeze_lfnn()
                with torch.no_grad():
                    x = torch.tensor([[.1, -.5], [.4, .2]])
                    torch.testing.assert_close(model(x), reference(x), rtol=0, atol=0)
                metadata = inspect_model_checkpoint(path)
                self.assertEqual(metadata["model_options"], expected_options)
                quality = json.loads((layout["training"] / "training_quality.json").read_text())
                self.assertFalse(quality["independent_test_performed"])
                self.assertFalse(quality["independent_accuracy_certified"])
                for key, split_name in (("lf_fit", "lf_train"), ("lf_internal_validation", "lf_validation"),
                                        ("hf_fit", "hf_train"), ("hf_internal_validation", "hf_validation")):
                    split = quality["splits"][key]
                    self.assertEqual(split["rows"], 9 * len(checkpoint["design_splits"][split_name]))
                    self.assertTrue(all(row["frequency_points"] == 9 for row in split["per_design"]))
                    self.assertTrue(np.isfinite(split["complex_rmse"]))
                    self.assertEqual({row["design_id"] for row in split["per_design"]},
                                     set(checkpoint["design_splits"][split_name]))
                history = json.loads((layout["training"] / "training_history.json").read_text())
                for stage in ("lf", "hf"):
                    self.assertIn("best_stage", history[stage])
                    self.assertEqual(len(history[stage]["stages"]), len(history[stage]["validation_loss"]))
                    self.assertGreaterEqual(len(history[stage]["train_loss"]), 2)
        finally:
            torch.set_num_threads(old_threads)

    def test_legacy_checkpoint_without_model_options_loads_as_tanh(self):
        with tempfile.TemporaryDirectory() as directory:
            model = MFSNN(input_dim=2, lf_hidden=[5], hf_hidden=[5])
            checkpoint = {
                "model_state_dict": model.state_dict(), "input_columns": ["x", "frequency"],
                "lf_hidden": [5], "hf_hidden": [5], "input_scaler": {}, "hf_target_scaler": {},
                "frequency": {}, "antenna": {"variables": {"x": [0, 1]}},
            }
            path = Path(directory) / "legacy.pt"
            torch.save(checkpoint, path)
            loaded, _, _ = load_model(path, torch.device("cpu"))
            loaded.freeze_lfnn()
            model.freeze_lfnn()
            with torch.no_grad():
                x = torch.tensor([[.3, -.5]])
                torch.testing.assert_close(loaded(x), model(x), rtol=0, atol=0)
            self.assertEqual(inspect_model_checkpoint(path)["model_options"], MODEL_OPTION_DEFAULTS)

    def test_frequency_features_checkpoint_preserves_nine_physical_input_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            columns = ["Rx", "Ry", "Gx", "Gy", "H1", "w1", "w0", "g", "frequency"]
            options = {**MODEL_OPTION_DEFAULTS, "frequency_features": [.25, .5, 1, 2]}
            model = MFSNN(input_dim=9, lf_hidden=[5], hf_hidden=[5], **options)
            model.freeze_lfnn()
            checkpoint = {
                "model_state_dict": model.state_dict(), "input_columns": columns,
                "lf_hidden": [5], "hf_hidden": [5], "model_options": options,
                "input_scaler": {}, "hf_target_scaler": {}, "frequency": {},
                "antenna": {"variables": {name: [0, 1] for name in columns[:-1]}},
            }
            path = Path(directory) / "frequency_features.pt"
            torch.save(checkpoint, path)
            loaded, restored, _ = load_model(path, torch.device("cpu"))
            self.assertEqual(restored["input_columns"], columns)
            self.assertEqual(len(restored["input_columns"]), 9)
            self.assertEqual(restored["model_options"]["frequency_features"], [.25, .5, 1, 2])
            x = torch.tensor([[.3] * 8 + [-.5], [.7] * 8 + [.8]])
            with torch.no_grad():
                torch.testing.assert_close(loaded(x), model(x), rtol=0, atol=0)
                torch.testing.assert_close(loaded.forward_lf(x), model.forward_lf(x), rtol=0, atol=0)
            metadata = inspect_model_checkpoint(path)
            self.assertEqual(metadata["design_columns"], columns[:-1])
            self.assertEqual(metadata["model_options"]["frequency_features"], [.25, .5, 1, 2])
            checkpoint["model_options"] = {**options, "frequency_features": [False]}
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "frequency_features"):
                load_model(path, torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "frequency_features"):
                inspect_model_checkpoint(path)

    def test_worst_error_reports_optimistic_predictions_on_native_grid(self):
        frame = pd.DataFrame({
            "design_id": ["a"] * 3 + ["b"] * 3, "frequency": [3.1, 5, 10.6] * 2,
            "ReS11": [.5, .1, .2, 1, .5, .3], "ImS11": [0.] * 6,
        })
        prediction = frame[["ReS11", "ImS11"]].to_numpy() * .5
        result = curve_quality_metrics(frame, prediction)
        self.assertAlmostEqual(result["worst_s11_mean_error_db"], -6.020599913, places=7)
        self.assertAlmostEqual(result["worst_s11_max_abs_error_db"], 6.020599913, places=7)
        self.assertAlmostEqual(result["complex_rmse"], np.sqrt(np.mean(frame.ReS11.to_numpy() ** 2)) * .5)
        self.assertTrue(all(row["true_worst_frequency_ghz"] == 3.1 for row in result["per_design"]))
        with self.assertRaisesRegex(ValueError, "finite native"):
            curve_quality_metrics(frame, prediction[:-1])

    def test_peak_context_preserves_designs_native_grid_and_legacy_mse_subset(self):
        frequencies = np.linspace(3.1, 10.6, 9)
        frame = pd.concat([pd.DataFrame({
            "design_id": design, "x": x, "frequency": frequencies,
            "ReS11": .1 + .01 * frequencies + x, "ImS11": .02 * frequencies,
        }) for design, x in (("fit_b", .1), ("fit_a", .2), ("val_c", .3))], ignore_index=True)
        # Shuffling rows must not scramble a curve or merge geometries.
        frame = frame.sample(frac=1, random_state=12).reset_index(drop=True)
        fit_frame = frame[frame.design_id.isin(["fit_b", "fit_a"])]
        x_scaler = StandardScaler.fit(fit_frame[["x", "frequency"]].to_numpy())
        y_scaler = StandardScaler.fit(fit_frame[["ReS11", "ImS11"]].to_numpy())
        arguments = (frame, ["fit_b", "fit_a"], ["val_c"], ["x", "frequency"], x_scaler, y_scaler, 5)
        context = build_hf_curve_context(*arguments)
        self.assertEqual(context["train_x"].shape, (2, 9, 2))
        self.assertEqual(context["train_y"].shape, (2, 9, 2))
        self.assertEqual(context["validation_x"].shape, (1, 9, 2))
        np.testing.assert_array_equal(context["mse_indices"], [0, 2, 4, 6, 8])
        np.testing.assert_array_equal(context["frequency_grid"], frequencies)
        original = x_scaler.inverse_transform(context["train_x"][0])
        np.testing.assert_allclose(original[:, 0], .1, atol=1e-7)
        np.testing.assert_allclose(original[:, 1], frequencies, atol=1e-6)
        self.assertEqual(context["validation_design_ids"], ["val_c"])
        altered = frame.copy()
        altered.loc[(altered.design_id == "val_c") & (altered.frequency == frequencies[2]), "frequency"] += .001
        with self.assertRaisesRegex(ValueError, "identical complete frequency grid"):
            build_hf_curve_context(altered, *arguments[1:])
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_hf_curve_context(frame, ["fit_a"], ["fit_a"], *arguments[3:])

    def test_positive_peak_weight_records_full_curve_loss_without_changing_fit_split(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                config, layout = self.fixture(directory)
                config["training"].update(hf_band_peak_weight=.5, hf_peak_db_scale=6.)
                with patch("linux_mfsnn_trainer.pipeline.choose_device", return_value=torch.device("cpu")), \
                        patch("linux_mfsnn_trainer.pipeline.plot_training_history"), \
                        patch("linux_mfsnn_trainer.pipeline.plot_prediction_curve",
                              side_effect=lambda frame, *_args, **_kwargs: frame.design_id.iloc[0]), \
                        redirect_stdout(io.StringIO()):
                    train_campaign(config)
                checkpoint = torch.load(layout["training"] / "mfsnn_model.pt", map_location="cpu", weights_only=False)
                recipe = checkpoint["hf_loss_recipe"]
                self.assertEqual(recipe["name"], "standardized_complex_mse_plus_band_peak_db")
                self.assertEqual(recipe["base_mse_frequency_points"], 5)
                self.assertEqual(recipe["peak_frequency_points"], 9)
                self.assertEqual(recipe["hf_training_peak_rows"], 5 * 9)
                self.assertEqual(recipe["hf_validation_peak_rows"], 9)
                self.assertEqual(checkpoint["training_summary"]["hf_loss_recipe"], recipe)
                self.assertFalse(recipe["paper_loss_reproduction"])
                self.assertFalse(checkpoint["evaluation"]["independent_test_performed"])
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
