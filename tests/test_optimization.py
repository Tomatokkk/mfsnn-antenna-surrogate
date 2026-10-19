import copy
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from optimization.candidate import build_s11_response
from optimization.controller import OptimizationController
from optimization.objective import (
    MINIMIZE_MAXIMUM_S11,
    TARGET_BANDWIDTH,
    S11Objective,
    S11ObjectiveConfig,
)
from optimization.optimizer import AntennaOptimizer, OptimizationSettings
from optimization.pso import PSOConfig, ParticleSwarmOptimizer
from optimization.surrogate import SurrogateInterface
from shared.config import DEFAULT_CONFIG


class FakeSurrogate(SurrogateInterface):
    def __init__(self):
        self._metadata = {
            "model_path": "/models/fake.pt",
            "model_version": "fake-v1",
            "design_columns": ["x", "fixed"],
            "bounds": {"x": [0.0, 1.0], "fixed": [1.0, 2.0]},
            "frequency": {"start_ghz": 3.0, "stop_ghz": 11.0, "export_points": 41},
        }

    @property
    def metadata(self):
        return self._metadata

    def predict_s11(self, parameters, frequencies):
        x = float(parameters["x"])
        db = -12.0 + 20.0 * (x - 0.3) ** 2
        frequency = np.asarray(frequencies, dtype=float)
        linear = np.full_like(frequency, 10.0 ** (db / 20.0))
        return build_s11_response(frequency, linear, np.zeros_like(linear))

    def predict_batch(self, parameters, frequencies):
        return [self.predict_s11(value, frequencies) for value in parameters]


class TestObjective(unittest.TestCase):
    def test_minimize_maximum_s11(self):
        response = build_s11_response(
            [3.1, 4.0, 5.0],
            10 ** (np.asarray([-12.0, -8.0, -11.0]) / 20.0),
            [0.0, 0.0, 0.0],
        )
        score = S11Objective(
            S11ObjectiveConfig(3.1, 5.0, -10.0, MINIMIZE_MAXIMUM_S11)
        ).evaluate(response)
        self.assertAlmostEqual(score.worst_s11_db, -8.0)
        self.assertAlmostEqual(score.fitness, -8.0)

    def test_target_bandwidth_adds_squared_penalty(self):
        response = build_s11_response(
            [3.1, 4.0], 10 ** (np.asarray([-8.0, -12.0]) / 20.0), [0.0, 0.0]
        )
        score = S11Objective(
            S11ObjectiveConfig(3.1, 4.0, -10.0, TARGET_BANDWIDTH, 0.5)
        ).evaluate(response)
        self.assertAlmostEqual(score.penalty, 4.0)
        self.assertAlmostEqual(score.fitness, -6.0)

    def test_incomplete_invalid_or_unsorted_band_cannot_pass(self):
        objective = S11Objective(S11ObjectiveConfig(3.1, 10.6, -30.))
        for frequency, db in [([3.1, 4.], [-40., -40.]),
                              ([3.1, 5., 10.6], [-40., np.nan, -40.]),
                              ([10.6, 3.1], [-40., -40.])]:
            self.assertFalse(np.isfinite(objective.evaluate({"frequency": frequency, "s11_db": db}).fitness))

    def test_target_does_not_change_default_minimax_ranking(self):
        response = {"frequency": [3.1, 10.6], "s11_db": [-15., -20.]}
        for target in (-10., -30.):
            score = S11Objective(S11ObjectiveConfig(3.1, 10.6, target)).evaluate(response)
            self.assertEqual(score.fitness, -15.)


class TestPSO(unittest.TestCase):
    def test_seeded_swarm_converges_and_stays_bounded(self):
        seen = []

        def evaluate(positions):
            seen.append(positions.copy())
            return np.sum((positions - np.asarray([0.25, 0.75])) ** 2, axis=1)

        optimizer = ParticleSwarmOptimizer(
            [[0.0, 1.0], [0.0, 1.0]],
            PSOConfig(population_size=20, iterations=60, random_seed=7),
        )
        result = optimizer.run(evaluate)
        self.assertLess(result.best_fitness, 1e-5)
        self.assertTrue(np.allclose(result.best_position, [0.25, 0.75], atol=0.01))
        self.assertTrue(all(np.all((batch >= 0.0) & (batch <= 1.0)) for batch in seen))


class TestAntennaOptimizer(unittest.TestCase):
    def _settings(self):
        return OptimizationSettings(
            parameter_bounds={"x": (0.0, 1.0)},
            baseline_parameters={"x": 0.9, "fixed": 1.5},
            objective=S11ObjectiveConfig(3.1, 10.6, -10.0),
            pso=PSOConfig(population_size=12, iterations=35, random_seed=3),
            top_n=5,
            evaluation_points=31,
        )

    def test_optimizer_returns_ranked_candidates_and_improves_baseline(self):
        result = AntennaOptimizer(FakeSurrogate(), self._settings()).run()
        self.assertEqual(len(result.top_candidates), 5)
        self.assertEqual([item.rank for item in result.top_candidates], [1, 2, 3, 4, 5])
        self.assertLess(result.best.worst_s11_db, result.baseline.worst_s11_db)
        self.assertAlmostEqual(result.best.parameters["x"], 0.3, places=2)
        self.assertEqual(result.model_batch_requests, 36)
        self.assertEqual(result.design_curves_predicted, 1 + 12 * 35)
        self.assertEqual(result.network_rows_predicted, (1 + 12 * 35) * 31)

    def test_extrapolation_is_rejected_by_default(self):
        settings = self._settings()
        settings.parameter_bounds["x"] = (-0.1, 1.0)
        with self.assertRaisesRegex(ValueError, "exceeds the surrogate training domain"):
            AntennaOptimizer(FakeSurrogate(), settings)

    def test_geometry_invalid_particles_are_never_predicted_or_ranked(self):
        class CheckedSurrogate(FakeSurrogate):
            def predict_s11(self, parameters, frequencies):
                if parameters["x"] < 0.55:
                    raise AssertionError("Invalid geometry sent to surrogate")
                return super().predict_s11(parameters, frequencies)
        result = AntennaOptimizer(
            CheckedSurrogate(), self._settings(),
            design_validator=lambda parameters: parameters["x"] >= 0.55,
        ).run()
        self.assertGreaterEqual(result.best.parameters["x"], 0.55)
        self.assertTrue(all(item.parameters["x"] >= 0.55 for item in result.top_candidates))

    def test_invalid_geometry_baseline_is_rejected_before_prediction(self):
        with self.assertRaisesRegex(ValueError, "几何约束"):
            AntennaOptimizer(FakeSurrogate(), self._settings(), lambda _: False).run()

    def test_unoptimized_baseline_parameter_cannot_extrapolate_silently(self):
        settings = self._settings()
        settings.baseline_parameters["fixed"] = 99
        with self.assertRaisesRegex(ValueError, "Baseline fixed"):
            AntennaOptimizer(FakeSurrogate(), settings)

    def test_known_baseline_is_retained_even_with_one_swarm_iteration(self):
        settings = self._settings()
        settings.baseline_parameters["x"] = .3
        settings = replace(settings, pso=PSOConfig(population_size=2, iterations=1))
        result = AntennaOptimizer(FakeSurrogate(), settings).run()
        self.assertEqual(result.best.parameters["x"], .3)
        self.assertEqual(result.best.parameters, result.top_candidates[0].parameters)

    def test_reference_baseline_outside_selected_search_range_cannot_be_ranked(self):
        settings = self._settings()
        settings.baseline_parameters["x"] = .3
        settings.parameter_bounds["x"] = (.6, 1.)
        result = AntennaOptimizer(FakeSurrogate(), settings).run()
        self.assertTrue(all(item.parameters["x"] >= .6 for item in result.top_candidates))

    def test_controller_writes_reproducible_first_stage_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            config["antenna"]["variables"] = {"x": [0.0, 1.0], "fixed": [1.0, 2.0]}
            config["antenna"]["name"] = "fake_test"
            config["antenna"]["screening"] = {"constraints": []}
            settings = self._settings()
            controller = OptimizationController(config, FakeSurrogate(), settings)
            result = controller.run()
            self.assertFalse(result.pso_result.stopped)
            for name in (
                "config.json",
                "pso_history.csv",
                "top_candidates.csv",
                "best_parameters.json",
                "mfsnn_prediction.csv",
                "optimization_log.txt",
                "convergence.png",
                "s11_comparison.png",
            ):
                self.assertTrue((controller.output_dir / name).exists(), name)

    def test_controller_hf_verification_writes_comparison_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            config["antenna"]["variables"] = {"x": [0.0, 1.0], "fixed": [1.0, 2.0]}
            config["antenna"]["name"] = "fake_test"
            config["antenna"]["screening"] = {"constraints": []}
            surrogate = FakeSurrogate()
            result_csv = Path(directory) / "fake_cst.csv"

            class FakeCampaign:
                def validate_prediction(self, parameters):
                    response = surrogate.predict_s11(parameters, np.linspace(3.1, 10.6, 31))
                    pd.DataFrame(
                        {
                            "frequency": response["frequency"],
                            "ReS11": response["re_s11"],
                            "ImS11": response["im_s11"],
                        }
                    ).to_csv(result_csv, index=False)
                    return {
                        "s11_csv": str(result_csv),
                        "task_id": "fake_hf",
                        "solver_seconds": 1.2,
                    }

            controller = OptimizationController(
                config,
                surrogate,
                self._settings(),
                campaign_controller_factory=lambda **_kwargs: FakeCampaign(),
            )
            controller.run()
            metrics = controller.verify_best()
            self.assertEqual(metrics["status"], "PASS")
            for name in (
                "cst_hf_result.csv",
                "comparison.csv",
                "verification_metrics.json",
                "s11_comparison.png",
            ):
                self.assertTrue((controller.output_dir / name).exists(), name)

    def test_hf_peak_between_prediction_points_cannot_be_hidden_by_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            config["antenna"]["variables"] = {"x": [0., 1.], "fixed": [1., 2.]}
            config["antenna"]["name"] = "mock_peak_fixture"
            config["antenna"]["screening"] = {"constraints": []}
            surrogate = FakeSurrogate()
            result_csv = Path(directory)/"hf_peak.csv"
            class PeakCampaign:
                def validate_prediction(self, parameters):
                    f = np.unique(np.r_[np.linspace(3.1, 10.6, 31), 3.15])
                    r = surrogate.predict_s11(parameters, f)
                    r["re_s11"][f == 3.15] = 10**(-5/20)
                    pd.DataFrame({"frequency": f, "ReS11": r["re_s11"], "ImS11": r["im_s11"]}).to_csv(result_csv, index=False)
                    return {"s11_csv": str(result_csv), "task_id": "mock_peak"}
            controller = OptimizationController(config, surrogate, self._settings(),
                campaign_controller_factory=lambda **_: PeakCampaign())
            controller.run()
            metrics = controller.verify_best()
            self.assertEqual(metrics["status"], "FAIL")
            self.assertAlmostEqual(metrics["cst_worst_s11_db"], -5.)
            self.assertEqual(metrics["hf_acceptance_points"], 32)
            comparison = pd.read_csv(controller.output_dir/"comparison.csv")
            self.assertAlmostEqual(comparison.loc[np.isclose(comparison.frequency, 3.15), "cst_hf_optimized_s11_db"].iloc[0], -5.)


if __name__ == "__main__":
    unittest.main()
