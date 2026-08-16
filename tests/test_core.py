import unittest

import numpy as np
import torch

from mfsnn.models import LinearHFNN, MFSNN
from mfsnn.sampling import latin_hypercube_sampling
from mfsnn.simulators import FakeSimulator


class TestSampling(unittest.TestCase):
    def test_lhs_occupies_every_stratum_once(self):
        bounds = {"Rx": (5.0, 15.5), "Ry": (5.0, 15.5), "Gx": (6.0, 11.0), "Gy": (6.0, 11.0)}
        n_samples = 32
        frame = latin_hypercube_sampling(n_samples, bounds, seed=7)
        for name, (lower, upper) in bounds.items():
            unit = (frame[name].to_numpy() - lower) / (upper - lower)
            strata = np.floor(unit * n_samples).astype(int)
            np.testing.assert_array_equal(np.sort(strata), np.arange(n_samples))


class TestSimulator(unittest.TestCase):
    def test_fidelity_responses_are_correlated_but_different(self):
        frequency = np.linspace(2.0, 6.0, 81)
        parameter = {"Rx": 8.5, "Ry": 12.0, "Gx": 7.3, "Gy": 9.1, "frequency": frequency}
        simulator = FakeSimulator()
        low = np.column_stack(simulator.simulate_low_fidelity(parameter))
        high = np.column_stack(simulator.simulate_high_fidelity(parameter))
        correlation = np.corrcoef(low.ravel(), high.ravel())[0, 1]
        self.assertGreater(correlation, 0.8)
        self.assertGreater(np.max(np.abs(low - high)), 1e-3)
        self.assertLessEqual(np.max(np.linalg.norm(high, axis=1)), 0.986)

    def test_cst_style_run_accepts_a_scalar_frequency(self):
        output = FakeSimulator().run(
            {"Rx": 10.0, "Ry": 11.0, "Gx": 8.0, "Gy": 9.0, "frequency": 3.5}
        )
        self.assertTrue(all(isinstance(value, float) for value in output))


class TestArchitecture(unittest.TestCase):
    def test_stacked_output_and_freeze(self):
        model = MFSNN()
        self.assertIsInstance(model.hfnn2, LinearHFNN)
        self.assertEqual(tuple(model(torch.zeros(4, 5)).shape), (4, 2))
        model.freeze_lfnn()
        self.assertTrue(all(not parameter.requires_grad for parameter in model.lfnn.parameters()))
        self.assertEqual(tuple(model(torch.zeros(4, 5)).shape), (4, 2))


if __name__ == "__main__":
    unittest.main()
