"""Architecture compatibility checks; these tests do not invoke any simulator."""

import copy
import io
import unittest

import torch
from torch import nn

from mfsnn.models import LFNN, LinearHFNN, MFSNN, NonlinearHFNN


class TestModelOptions(unittest.TestCase):
    def test_legacy_position_arguments_and_state_keys_are_unchanged(self):
        # Reconstruct the legacy architecture independently, including its RNG order.
        class LegacyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lfnn = nn.Module()
                self.lfnn.network = nn.Sequential(nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 2))
                self.hfnn1 = nn.Module()
                self.hfnn1.network = nn.Sequential(nn.Linear(7, 3), nn.Tanh(), nn.Linear(3, 2))
                self.hfnn2 = nn.Module()
                self.hfnn2.linear = nn.Linear(7, 2)

        torch.manual_seed(19)
        legacy = LegacyModel()
        torch.manual_seed(19)
        model = MFSNN(5, (4,), (3,))
        self.assertEqual(list(model.state_dict()), list(legacy.state_dict()))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, legacy.state_dict()[name], rtol=0, atol=0)
        model.load_state_dict(legacy.state_dict(), strict=True)
        self.assertIsInstance(model.lfnn.network[1], nn.Tanh)
        self.assertIsInstance(model.hfnn1.network[1], nn.Tanh)

    def test_leaky_relu_is_used_in_both_nonlinear_branches(self):
        model = MFSNN(5, (8, 4), (6,), activation="leaky_relu", negative_slope=0.03)
        for branch in (model.lfnn, model.hfnn1):
            activations = [layer for layer in branch.network if isinstance(layer, nn.LeakyReLU)]
            self.assertTrue(activations)
            self.assertTrue(all(layer.negative_slope == 0.03 for layer in activations))
            self.assertFalse(any(isinstance(layer, nn.Tanh) for layer in branch.network))
        self.assertIsInstance(model.hfnn2, LinearHFNN)
        self.assertEqual(list(model.hfnn2.children()), [model.hfnn2.linear])
        self.assertEqual(tuple(model(torch.randn(3, 5)).shape), (3, 2))

    def test_xavier_initializes_every_linear_and_preserves_loaded_weights(self):
        for activation, slope in (("tanh", 0.01), ("leaky_relu", 0.07)):
            with self.subTest(activation=activation):
                model = MFSNN(5, (9,), (7,), activation=activation,
                              negative_slope=slope, initialization="xavier")
                hidden_gain = nn.init.calculate_gain(activation, slope)
                outputs = {id(model.lfnn.network[-1]), id(model.hfnn1.network[-1]),
                           id(model.hfnn2.linear)}
                for layer in model.modules():
                    if isinstance(layer, nn.Linear):
                        gain = 1.0 if id(layer) in outputs else hidden_gain
                        limit = gain * (6.0 / (layer.in_features + layer.out_features)) ** 0.5
                        self.assertLessEqual(float(layer.weight.abs().max()), limit + 1e-6)
                        torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))
                saved = copy.deepcopy(model.state_dict())
                loaded = MFSNN(5, (9,), (7,), activation=activation,
                               negative_slope=slope, initialization="xavier")
                loaded.load_state_dict(saved)
                x = torch.randn(4, 5)
                torch.testing.assert_close(loaded(x), model(x), rtol=0, atol=0)
                # A forward pass must never rerun initialization.
                loaded(x)
                for name, value in loaded.state_dict().items():
                    torch.testing.assert_close(value, saved[name], rtol=0, atol=0)

    def test_frozen_lf_and_summed_hf_output_are_preserved(self):
        model = MFSNN(5, (6,), (4,), activation="leaky_relu", initialization="xavier")
        model.freeze_lfnn()
        before = copy.deepcopy(model.lfnn.state_dict())
        x = torch.randn(5, 5)
        with torch.no_grad():
            stacked = torch.cat((x, model.forward_lf(x)), dim=1)
            expected = model.hfnn1(stacked) + model.hfnn2(stacked)
        prediction = model(x)
        torch.testing.assert_close(prediction, expected)
        prediction.square().mean().backward()
        self.assertFalse(model.lfnn.training)
        self.assertTrue(all(not parameter.requires_grad and parameter.grad is None
                            for parameter in model.lfnn.parameters()))
        self.assertTrue(all(parameter.grad is not None for parameter in model.hfnn1.parameters()))
        self.assertTrue(all(parameter.grad is not None for parameter in model.hfnn2.parameters()))
        for name, value in model.lfnn.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        model.unfreeze_lfnn()
        self.assertTrue(all(parameter.requires_grad for parameter in model.lfnn.parameters()))

    def test_invalid_options_fail_for_each_nonlinear_constructor(self):
        cases = ({"activation": "relu"}, {"initialization": "he"},
                 {"negative_slope": -0.1}, {"negative_slope": float("nan")},
                 {"negative_slope": float("inf")}, {"negative_slope": True})
        for constructor in (LFNN, NonlinearHFNN, MFSNN):
            for options in cases:
                with self.subTest(constructor=constructor.__name__, options=options):
                    with self.assertRaises(ValueError):
                        constructor(**options)

    def test_empty_frequency_features_preserve_legacy_weights_and_predictions(self):
        torch.manual_seed(93)
        default = MFSNN(5, (4,), (3,))
        torch.manual_seed(93)
        explicit_empty = MFSNN(5, (4,), (3,), frequency_features=[])
        self.assertIsInstance(default.frequency_embedding, nn.Identity)
        self.assertFalse(list(default.frequency_embedding.parameters()))
        self.assertFalse(list(default.frequency_embedding.buffers()))
        self.assertEqual(list(default.state_dict()), list(explicit_empty.state_dict()))
        x = torch.randn(3, 5)
        for name, value in default.state_dict().items():
            torch.testing.assert_close(value, explicit_empty.state_dict()[name], rtol=0, atol=0)
        torch.testing.assert_close(default(x), explicit_empty(x), rtol=0, atol=0)

    def test_frequency_features_use_standardized_last_input_and_shared_branch_features(self):
        model = MFSNN(3, (4,), (3,), frequency_features=[0.25, 0.5])
        # The first two columns are geometry; the last is standardized frequency.
        x = torch.tensor([[9.0, -4.0, 0.0], [7.0, 8.0, 1.0]])
        expected = torch.tensor([[9.0, -4.0, 0.0, 0.0, 1.0, 0.0, 1.0],
                                 [7.0, 8.0, 1.0, 1.0, 0.0, 0.0, -1.0]])
        torch.testing.assert_close(model.frequency_embedding(x), expected, atol=1e-6, rtol=0)
        with torch.no_grad():
            lf = model.lfnn(expected)
            stacked = torch.cat((expected, lf), dim=1)
            summed = model.hfnn1(stacked) + model.hfnn2(stacked)
        torch.testing.assert_close(model.forward_lf(x), lf, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(model(x), summed, atol=1e-6, rtol=1e-6)
        self.assertEqual(model.lfnn.network[0].in_features, 7)
        self.assertEqual(model.hfnn1.network[0].in_features, 9)
        self.assertEqual(model.hfnn2.linear.in_features, 9)
        self.assertFalse(list(model.frequency_embedding.parameters()))

    def test_frequency_buffer_persists_after_save_load_and_lf_freeze(self):
        coefficients = [0.25, 0.5, 1.0, 2.0]
        model = MFSNN(3, (4,), (3,), frequency_features=coefficients)
        self.assertIn("frequency_embedding.coefficients", model.state_dict())
        model.freeze_lfnn()
        x = torch.randn(5, 3)
        model(x).square().mean().backward()
        self.assertTrue(all(parameter.grad is None and not parameter.requires_grad
                            for parameter in model.lfnn.parameters()))
        self.assertTrue(all(parameter.grad is not None for parameter in model.hfnn1.parameters()))
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = MFSNN(3, (4,), (3,), frequency_features=coefficients)
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
        torch.testing.assert_close(restored.frequency_embedding.coefficients,
                                   torch.tensor(coefficients), rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            MFSNN(3, (4,), (3,)).load_state_dict(model.state_dict())
        # An old loader that inferred the expanded input size still sees the buffer mismatch.
        with self.assertRaises(RuntimeError):
            MFSNN(11, (4,), (3,)).load_state_dict(model.state_dict())

    def test_invalid_frequency_coefficients_fail(self):
        for coefficients in (None, 0.5, "0.5", [0.0], [-1.0], [float("nan")],
                             [float("inf")], [True], ["0.5"], [complex(1, 0)],
                             [1e300], [1e-300]):
            with self.subTest(coefficients=coefficients):
                with self.assertRaises(ValueError):
                    MFSNN(frequency_features=coefficients)


if __name__ == "__main__":
    unittest.main()
