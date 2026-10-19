"""CPU-only checks for the optional whole-curve HF engineering objective."""

import copy
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from mfsnn.models import MFSNN
from mfsnn.training import (_band_peak_loss, _curve_objective, _prepare_band_peak_data,
                            set_seed, train_hf_branches, train_lfnn)


class TestBandPeakTraining(unittest.TestCase):
    def context(self):
        generator = torch.Generator().manual_seed(51)
        train_x = torch.randn(2, 5, 3, generator=generator)
        val_x = torch.randn(1, 5, 3, generator=generator)
        return {
            "train_x": train_x, "train_y": 0.1 * train_x[..., :2],
            "validation_x": val_x, "validation_y": 0.1 * val_x[..., :2],
            "target_mean": torch.tensor([0.2, 0.1]),
            "target_scale": torch.tensor([0.3, 0.4]),
            "mse_indices": torch.tensor([0, 2, 4]),
        }

    def loaders(self, context):
        result = []
        for split in ("train", "validation"):
            x = context[f"{split}_x"][:, context["mse_indices"], :].reshape(-1, 3)
            y = context[f"{split}_y"][:, context["mse_indices"], :].reshape(-1, 2)
            result.append(DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False))
        return result

    def train_hf(self, model, context, options, curve_data=None):
        with redirect_stdout(io.StringIO()):
            return train_hf_branches(
                model, *self.loaders(context), learning_rate=0.01, weight_decay=1e-5,
                max_epochs=3, patience=3, min_delta=0.0, device=torch.device("cpu"),
                options=options, curve_data=curve_data,
            )

    def test_peak_uses_physical_inverse_scaling_and_all_native_frequencies(self):
        mean = torch.tensor([0.2, -0.1], dtype=torch.float64)
        scale = torch.tensor([0.5, 2.0], dtype=torch.float64)
        physical_truth = torch.tensor([[[0.3, 0.4], [0.6, 0.8], [0.1, 0.0]]], dtype=torch.float64)
        physical_prediction = physical_truth * 0.5
        truth = (physical_truth - mean) / scale
        prediction = (physical_prediction - mean) / scale
        indices = torch.tensor([0, 2])
        result = _band_peak_loss(prediction, truth, mean, scale, indices, 0.25, 6.0)
        complex_mse = (prediction[:, indices] - truth[:, indices]).square().mean()
        expected_peak = 20.0 * np.log10(0.5)
        torch.testing.assert_close(result, complex_mse + 0.25 * (expected_peak / 6.0) ** 2)

    def test_peak_term_has_gradient_at_a_frequency_excluded_from_component_mse(self):
        truth = torch.tensor([[[0.2, 0.0], [0.8, 0.0], [0.1, 0.0]]])
        prediction = truth.clone()
        prediction[0, 1, 0] = 0.5
        prediction.requires_grad_(True)
        indices = torch.tensor([0, 2])
        mean, scale = torch.zeros(2), torch.ones(2)
        self.assertEqual(float(_band_peak_loss(prediction, truth, mean, scale, indices, 0, 6)), 0.0)
        loss = _band_peak_loss(prediction, truth, mean, scale, indices, 0.25, 6)
        loss.backward()
        self.assertGreater(float(loss), 0.0)
        self.assertLess(float(prediction.grad[0, 1, 0]), 0.0)

    def test_phase_error_is_still_penalized_when_peak_amplitude_is_exact(self):
        truth = torch.tensor([[[0.2, 0.1], [0.8, 0.2]]])
        prediction = -truth
        indices = torch.tensor([0, 1])
        mean, scale = torch.zeros(2), torch.ones(2)
        component_only = _band_peak_loss(prediction, truth, mean, scale, indices, 0, 6)
        combined = _band_peak_loss(prediction, truth, mean, scale, indices, 0.25, 6)
        self.assertGreater(float(combined), 0.0)
        torch.testing.assert_close(combined, component_only)

    def test_equal_component_mse_prefers_the_accurate_band_peak(self):
        truth = torch.tensor([[[0.2, 0.0], [0.8, 0.0]]])
        accurate_peak = torch.tensor([[[0.4, 0.0], [0.8, 0.0]]])
        optimistic_peak = torch.tensor([[[0.2, 0.0], [0.6, 0.0]]])
        args = (truth, torch.zeros(2), torch.ones(2), torch.tensor([0, 1]))
        torch.testing.assert_close(_band_peak_loss(accurate_peak, *args, 0, 6),
                                   _band_peak_loss(optimistic_peak, *args, 0, 6))
        self.assertLess(float(_band_peak_loss(accurate_peak, *args, 0.25, 6)),
                        float(_band_peak_loss(optimistic_peak, *args, 0.25, 6)))

    def test_hf_training_and_lbfgs_keep_lf_frozen_and_validation_out_of_gradients(self):
        set_seed(37)
        context = self.context()
        context["validation_y"].requires_grad_(True)
        model = MFSNN(3, (4,), (4,))
        lf_before = copy.deepcopy(model.lfnn.state_dict())
        hf_before = copy.deepcopy(model.hfnn1.state_dict())
        calls = []

        def traced(model_arg, data, split, weight, db_scale):
            calls.append((split, torch.is_grad_enabled()))
            return _curve_objective(model_arg, data, split, weight, db_scale)

        with patch("mfsnn.training._curve_objective", side_effect=traced):
            result = self.train_hf(model, context,
                                   {"hf_band_peak_weight": 0.25, "lbfgs_max_iter": 2}, context)
        self.assertEqual(result.objective_kind, "complex_mse_plus_band_peak")
        self.assertIn("lbfgs", result.stages)
        self.assertTrue(np.isfinite(result.validation_loss).all())
        self.assertTrue(any(split == "train" and grad for split, grad in calls))
        self.assertTrue(any(split == "validation" for split, _ in calls))
        self.assertFalse(any(split == "validation" and grad for split, grad in calls))
        self.assertIsNone(context["validation_y"].grad)
        for name, value in model.lfnn.state_dict().items():
            torch.testing.assert_close(value, lf_before[name], rtol=0, atol=0)
        self.assertTrue(all(not parameter.requires_grad and parameter.grad is None
                            for parameter in model.lfnn.parameters()))
        self.assertTrue(any(not torch.equal(value, hf_before[name])
                            for name, value in model.hfnn1.state_dict().items()))

    def test_zero_weight_exactly_retains_the_old_training_path(self):
        set_seed(45)
        context = self.context()
        original = MFSNN(3, (4,), (4,))
        zero_weight = copy.deepcopy(original)
        ordinary = self.train_hf(original, context, {"lbfgs_max_iter": 2})
        disabled = self.train_hf(zero_weight, context,
                                 {"lbfgs_max_iter": 2, "hf_band_peak_weight": 0.0,
                                  "hf_peak_db_scale": "ignored"}, {"invalid": "ignored"})
        self.assertEqual(ordinary.objective_kind, "complex_mse")
        self.assertEqual(ordinary, disabled)
        for name, value in original.state_dict().items():
            torch.testing.assert_close(value, zero_weight.state_dict()[name], rtol=0, atol=0)

    def test_positive_weight_requires_valid_context_and_options(self):
        context = self.context()
        for options, supplied in (
            ({"hf_band_peak_weight": 0.25}, None),
            ({"hf_band_peak_weight": -1}, context),
            ({"hf_band_peak_weight": float("nan")}, context),
            ({"hf_band_peak_weight": True}, context),
            ({"hf_band_peak_weight": 0.25, "hf_peak_db_scale": 0}, context),
            ({"hf_band_peak_weight": 0.25, "hf_peak_db_scale": float("inf")}, context),
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    self.train_hf(MFSNN(3, (4,), (4,)), context, options, supplied)
        malformed = (
            {"train_x": torch.zeros(2, 3)},
            {"train_y": torch.zeros(2, 5, 3)},
            {"validation_x": torch.zeros(1, 4, 3), "validation_y": torch.zeros(1, 4, 2)},
            {"target_mean": torch.zeros(3)},
            {"target_scale": torch.tensor([1.0, 0.0])},
            {"target_scale": torch.tensor([1.0, float("nan")])},
            {"train_y": torch.full((2, 5, 2), float("inf"))},
            {"mse_indices": torch.tensor([0.0, 2.0])},
            {"mse_indices": torch.tensor([True, False])},
            {"mse_indices": torch.tensor([0, 0])},
            {"mse_indices": torch.tensor([-1, 2])},
            {"mse_indices": torch.tensor([0, 5])},
        )
        for updates in malformed:
            with self.subTest(updates=updates):
                supplied = {**context, **updates}
                with self.assertRaises(ValueError):
                    _prepare_band_peak_data(supplied, torch.device("cpu"), torch.float32)

    def test_lf_stage_ignores_hf_peak_options(self):
        set_seed(61)
        context = self.context()
        ordinary = MFSNN(3, (4,), (4,))
        with_hf_options = copy.deepcopy(ordinary)
        kwargs = dict(learning_rate=0.01, weight_decay=0, max_epochs=2,
                      patience=2, min_delta=0, device=torch.device("cpu"))
        with redirect_stdout(io.StringIO()):
            baseline = train_lfnn(ordinary, *self.loaders(context), **kwargs)
            ignored = train_lfnn(with_hf_options, *self.loaders(context), **kwargs,
                                  options={"hf_band_peak_weight": 0.25, "hf_peak_db_scale": 0})
        self.assertEqual(baseline, ignored)
        self.assertEqual(ignored.objective_kind, "complex_mse")
        for name, value in ordinary.state_dict().items():
            torch.testing.assert_close(value, with_hf_options.state_dict()[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
