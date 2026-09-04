import copy
import tempfile
import unittest

import numpy as np

from optimization.candidate import build_s11_response
from optimization.surrogate import SurrogateInterface
from sensitivity.analyzer import (
    TARGET_VIOLATION,
    SensitivityAnalyzer,
    SensitivitySettings,
)
from sensitivity.controller import SensitivityController
from shared.config import DEFAULT_CONFIG


class AnalyticSurrogate(SurrogateInterface):
    def __init__(self):
        self._metadata = {
            "model_path": "/models/analytic.pt",
            "model_version": "test-v1",
            "design_columns": ["x", "y"],
            "bounds": {"x": [0.0, 10.0], "y": [0.0, 1.0]},
            "frequency": {"start_ghz": 3.0, "stop_ghz": 11.0, "export_points": 21},
        }

    @property
    def metadata(self):
        return self._metadata

    def predict_s11(self, parameters, frequencies):
        x_normalized = float(parameters["x"]) / 10.0
        y_normalized = float(parameters["y"])
        frequency = np.asarray(frequencies, dtype=float)
        db = (
            -14.0
            + 4.0 * x_normalized
            + 0.5 * y_normalized
            + 0.15 * np.sin(frequency)
        )
        linear = 10.0 ** (db / 20.0)
        return build_s11_response(frequency, linear, np.zeros_like(linear))

    def predict_batch(self, parameters, frequencies):
        return [self.predict_s11(value, frequencies) for value in parameters]


class TestSensitivityAnalyzer(unittest.TestCase):
    def _settings(self):
        return SensitivitySettings(
            parameter_bounds={"x": (0.0, 10.0), "y": (0.0, 1.0)},
            baseline_parameters={"x": 5.0, "y": 0.5},
            start_ghz=3.1,
            stop_ghz=10.6,
            base_samples=24,
            screening_samples=50,
            evaluation_points=15,
            finite_difference_fraction=0.03,
            elite_fraction=0.1,
            batch_size=32,
            random_seed=9,
        )

    def test_normalized_global_ranking_detects_dominant_parameter(self):
        result = SensitivityAnalyzer(AnalyticSurrogate(), self._settings()).run()
        self.assertEqual(result.parameter_sensitivity.iloc[0]["parameter"], "x")
        self.assertGreater(result.parameter_sensitivity.iloc[0]["importance"], 0.98)
        self.assertAlmostEqual(result.parameter_sensitivity["importance"].sum(), 1.0)
        self.assertEqual(result.model_batch_requests, 5)
        self.assertEqual(result.design_curves_predicted, 146)

    def test_active_direction_and_suggested_ranges_are_bounded(self):
        result = SensitivityAnalyzer(AnalyticSurrogate(), self._settings()).run()
        first = result.active_directions.iloc[0]
        self.assertTrue(bool(first["selected"]))
        self.assertGreater(abs(first["coefficient_x"]), abs(first["coefficient_y"]))
        for _, row in result.elite_ranges.iterrows():
            self.assertGreaterEqual(row["suggested_lower"], row["original_lower"])
            self.assertLessEqual(row["suggested_upper"], row["original_upper"])

    def test_unsupported_output_is_rejected_explicitly(self):
        settings = self._settings()
        settings.performance = "gain"
        with self.assertRaisesRegex(ValueError, "尚不能计算轴比或增益"):
            settings.validate(AnalyticSurrogate().metadata)

    def test_target_violation_metric_runs(self):
        settings = self._settings()
        settings.metric = TARGET_VIOLATION
        result = SensitivityAnalyzer(AnalyticSurrogate(), settings).run()
        self.assertEqual(len(result.parameter_sensitivity), 2)

    def test_controller_saves_reproducible_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            controller = SensitivityController(
                config, AnalyticSurrogate(), self._settings()
            )
            controller.run()
            for name in (
                "config.json",
                "parameter_sensitivity.csv",
                "active_directions.csv",
                "frequency_sensitivity.csv",
                "suggested_ranges.csv",
                "elite_candidates.csv",
                "summary.json",
                "sensitivity_log.txt",
                "parameter_importance.png",
                "frequency_sensitivity.png",
            ):
                self.assertTrue((controller.output_dir / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
