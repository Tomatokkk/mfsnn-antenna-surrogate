import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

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
from sensitivity.domain_controller import CSTDomainDiscoveryController
from sensitivity.domain_discovery import (
    DomainDiscoverySettings,
    run_adaptive_discovery,
)
from sensitivity.morris import MorrisSettings, generate_morris_design
from shared.config import DEFAULT_CONFIG
from shared.campaign import build_campaign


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

    def test_functional_morris_reports_uncertainty_and_curve_importance(self):
        from sensitivity.benchmarks import antenna_benchmarks, run_benchmark

        result = run_benchmark(antenna_benchmarks()[0])
        columns = result.parameter_sensitivity.columns
        self.assertIn("functional_mu_star", columns)
        self.assertIn("selection_probability", columns)
        self.assertIn("mu_star_ci_low", columns)
        self.assertTrue(
            np.all(result.parameter_sensitivity["mu_star_ci_high"] >= result.parameter_sensitivity["mu_star_ci_low"])
        )


class TestAdaptiveDomainDiscovery(unittest.TestCase):
    @staticmethod
    def _objective(parameters):
        return (
            (float(parameters["x"]) - 0.22) ** 2
            + 0.8 * (float(parameters["y"]) - 0.72) ** 2
            + 0.002 * (float(parameters["z"]) - 0.50) ** 2
            + 0.001 * (float(parameters["q"]) - 0.50) ** 2
        )

    def _settings(self):
        return DomainDiscoverySettings(
            initial_samples=36,
            adaptive_rounds=2,
            challenges_per_round=6,
            candidate_pool_size=2500,
            ensemble_size=10,
            random_seed=4,
        )

    def test_adaptive_discovery_recovers_sensitive_parameters_and_optimum_ranges(self):
        bounds = {name: (0.0, 1.0) for name in ("x", "y", "z", "q")}
        result, evaluations, history = run_adaptive_discovery(
            self._objective, bounds, self._settings()
        )
        selected = set(
            result.parameter_assessment.loc[result.parameter_assessment["selected"], "parameter"]
        )
        self.assertTrue({"x", "y"}.issubset(selected))
        ranges = result.recommended_ranges.set_index("parameter")
        self.assertLessEqual(float(ranges.loc["x", "recommended_lower"]), 0.22)
        self.assertGreaterEqual(float(ranges.loc["x", "recommended_upper"]), 0.22)
        self.assertLessEqual(float(ranges.loc["y", "recommended_lower"]), 0.72)
        self.assertGreaterEqual(float(ranges.loc["y", "recommended_upper"]), 0.72)
        self.assertLess(float(evaluations["objective"].min()), 0.01)
        self.assertEqual(len(history), 3)
        self.assertFalse(result.challenge_points.empty)

    def test_controller_prepares_separate_lf_exploration_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            baseline = {
                name: float(spec.get("value", config["antenna"].get("fixed", {}).get(name, 1.0)))
                for name, spec in config["antenna"].get("parameters", {}).items()
            }
            baseline.update(config["antenna"].get("fixed", {}))
            controller = CSTDomainDiscoveryController(
                config,
                {"Rx": (5.0, 15.5), "Ry": (5.0, 15.5)},
                baseline,
                MorrisSettings(trajectories=4, levels=6, candidate_trajectories=20),
                DomainDiscoverySettings(
                    initial_samples=12,
                    adaptive_rounds=1,
                    challenges_per_round=4,
                    candidate_pool_size=1000,
                    ensemble_size=8,
                ),
            )
            manifest = controller.prepare()
            self.assertEqual(len(manifest), 12)
            self.assertTrue((manifest["fidelity"] == "lf").all())
            self.assertTrue(controller.manifest_path.exists())
            self.assertFalse((Path(directory) / "data" / "campaign" / "manifest.csv").exists())

    def test_controller_analyzes_paired_lf_hf_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            baseline = {**config["antenna"].get("fixed", {})}
            controller = CSTDomainDiscoveryController(
                config,
                {"Rx": (5.0, 15.5), "Ry": (5.0, 15.5)},
                baseline,
                MorrisSettings(trajectories=4, levels=6, candidate_trajectories=20),
                DomainDiscoverySettings(
                    initial_samples=12,
                    adaptive_rounds=0,
                    challenges_per_round=4,
                    hf_validation_samples=4,
                    candidate_pool_size=1000,
                    ensemble_size=8,
                ),
            )
            lf_manifest = controller.prepare()
            hf_design = lf_manifest.head(4).copy()
            hf_design["design_id"] = [f"hf_{value}" for value in hf_design["design_id"]]
            hf_rows = controller._task_rows(hf_design, "hf", "hf_validation", 0)
            for row, (_, source) in zip(hf_rows, hf_design.iterrows()):
                row["paired_lf_task_id"] = str(source["task_id"])
            manifest = pd.concat([lf_manifest, pd.DataFrame(hf_rows)], ignore_index=True)
            frequency = np.linspace(3.1, 10.0, 21)
            for task in manifest.to_dict("records"):
                db = -5.0 - 0.08 * (float(task["Rx"]) - 9.5) ** 2 - 0.04 * (
                    float(task["Ry"]) - 11.0
                ) ** 2
                if task["fidelity"] == "hf":
                    db += 0.05
                linear = np.full_like(frequency, 10.0 ** (db / 20.0))
                job = Path(directory) / "cst" / "jobs" / str(task["task_id"])
                job.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    {
                        "frequency": frequency,
                        "ReS11": linear,
                        "ImS11": np.zeros_like(linear),
                    }
                ).to_csv(job / "s11.csv", index=False)
            manifest.to_csv(controller.manifest_path, index=False)
            result = controller.analyze(manifest)
            self.assertTrue(result.certificate["hf_validated"])
            self.assertEqual(result.certificate["level"], "High")
            self.assertTrue((controller.output_dir / "lf_hf_verification.csv").exists())

    def test_formal_campaign_respects_geometry_constraints(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            config["sampling"].update({"lf_designs": 40, "hf_designs": 12, "test_designs": 8})
            manifest = build_campaign(config, overwrite=True)
            fixed = config["antenna"]["fixed"]
            for task in manifest.to_dict("records"):
                values = {**fixed, **task}
                self.assertTrue(
                    _evaluate_constraint(
                        "w0/2 + g + Gx <= board_width/2", values
                    )
                )
                self.assertTrue(
                    _evaluate_constraint(
                        "Gy + H1 + g + 2*Ry <= board_length", values
                    )
                )


if __name__ == "__main__":
    unittest.main()
