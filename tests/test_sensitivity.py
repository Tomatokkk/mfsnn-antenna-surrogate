import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from optimization.candidate import build_s11_response
from optimization.surrogate import SurrogateInterface
from sensitivity.analyzer import (
    TARGET_VIOLATION,
    SensitivityAnalyzer,
    SensitivitySettings,
)
from sensitivity.controller import SensitivityController
from sensitivity.benchmarks import validate_benchmarks
from sensitivity.cst_screening import (
    CSTMorrisController,
    _evaluate_constraint,
    build_screening_config,
)
from sensitivity.morris import MorrisSettings, generate_morris_design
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


class TestPreModelMorrisScreening(unittest.TestCase):
    def test_geometry_constraint_language_rejects_code_execution(self):
        self.assertTrue(_evaluate_constraint("w0/2 + g < board_width/2", {"w0": 1.6, "g": 0.3, "board_width": 31.0}))
        with self.assertRaises(ValueError):
            _evaluate_constraint("__import__('os').system('whoami')", {})

    def test_design_has_r_k_plus_one_runs_and_one_change_per_step(self):
        bounds = {"a": (0.0, 1.0), "b": (2.0, 4.0), "c": (10.0, 20.0)}
        settings = MorrisSettings(trajectories=6, levels=6, candidate_trajectories=40)
        frame = generate_morris_design(bounds, settings)
        self.assertEqual(len(frame), 6 * (3 + 1))
        for _, trajectory in frame.groupby("trajectory_id"):
            trajectory = trajectory.sort_values("point_index")
            self.assertEqual(trajectory.iloc[0]["changed_parameter"], "")
            values = trajectory[list(bounds)].to_numpy(dtype=float)
            self.assertTrue(np.all(np.count_nonzero(np.diff(values, axis=0), axis=1) == 1))

    def test_screening_config_promotes_candidates_without_changing_geometry(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        geometry = copy.deepcopy(config["antenna"]["geometry"])
        prepared = build_screening_config(
            config,
            {"Rx": (5.0, 15.5), "g": (0.15, 0.55)},
            {name: float(spec.get("value", 1.0)) for name, spec in config["antenna"].get("parameters", {}).items()},
        )
        self.assertEqual(list(prepared["antenna"]["variables"]), ["Rx", "g"])
        self.assertEqual(prepared["antenna"]["geometry"], geometry)

    def test_controller_prepare_is_separate_from_formal_campaign(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            baseline = {
                name: float(spec.get("value", config["antenna"].get("fixed", {}).get(name, 1.0)))
                for name, spec in config["antenna"].get("parameters", {}).items()
            }
            baseline.update({"Rx": 10.25, "Ry": 10.25})
            controller = CSTMorrisController(
                config,
                {"Rx": (5.0, 15.5), "Ry": (5.0, 15.5)},
                baseline,
                MorrisSettings(trajectories=4, levels=6, candidate_trajectories=20),
            )
            manifest = controller.prepare()
            self.assertEqual(len(manifest), 12)
            self.assertTrue(controller.manifest_path.exists())
            self.assertFalse((Path(directory) / "data" / "campaign" / "manifest.csv").exists())

    def test_typical_antenna_benchmarks_recover_expected_parameters(self):
        report = validate_benchmarks()
        self.assertTrue(report["passed"].all(), report.to_string(index=False))


if __name__ == "__main__":
    unittest.main()
