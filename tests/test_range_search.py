"""Known optima and adverse evidence; no CST or surrogate claim is fabricated."""

import unittest
import copy
import tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from sensitivity.domain_discovery import DomainDiscoverySettings, _padded_interval, discover_parameter_domain
from sensitivity.range_search import bound_optimum_ranges, finalize_range_evidence, partition_unit_domain
from sensitivity.cst_screening import CSTMorrisController
from sensitivity.domain_controller import CSTDomainDiscoveryController
from sensitivity.morris import MorrisSettings
from shared.config import DEFAULT_CONFIG, parameter_catalog


class TestConditionalRangeBounds(unittest.TestCase):
    def test_repeated_known_optima_are_retained_in_every_dimension(self):
        # Analytically bounded gradients in normalized coordinates. A minimum
        # of Lipschitz functions is Lipschitz with the largest component bound.
        cases = (
            (lambda z: (z[:, 0] - .73) ** 2, {"x": .73}, 2.0),
            (lambda z: (z[:, 0] - .2) ** 2 + .8 * (z[:, 1] - .8) ** 2, {"x": .2, "y": .8}, 2.1),
            (lambda z: np.minimum((z[:, 0] - .15) ** 2 + (z[:, 1] - .75) ** 2,
                                  .04 + (z[:, 0] - .85) ** 2 + (z[:, 1] - .25) ** 2),
             {"x": .15, "y": .75}, 2.5),
            (lambda z: (z[:, 0] - 1) ** 2 + .002 * (z[:, 1] - .125) ** 2,
             {"x": 1., "y": .125}, 2.01),
        )
        for objective, optimum, k in cases:
            bounds = {name: (0., 1.) for name in optimum}
            for seed in range(10):
                with self.subTest(dimensions=len(bounds), seed=seed, optimum=optimum):
                    rng = np.random.default_rng(seed)
                    z = rng.uniform(size=(32, len(bounds)))
                    frame = pd.DataFrame(z, columns=list(bounds))
                    frame["objective"] = objective(z)
                    result = bound_optimum_ranges(frame, bounds, k, partition_budget=256, tolerance=.01)
                    ranges = result.ranges.set_index("parameter")
                    for name, value in optimum.items():
                        self.assertLessEqual(ranges.loc[name, "recommended_lower"], value)
                        self.assertGreaterEqual(ranges.loc[name, "recommended_upper"], value)
                    self.assertTrue(result.certificate["conditional_optimum_enclosure"])
                    self.assertFalse(result.certificate["global_optimum_certified"])

    def test_lower_bounds_and_epsilon_stop_are_valid(self):
        x = np.linspace(0., 1., 201)
        y = (x - .4) ** 2
        result = bound_optimum_ranges(pd.DataFrame({"x": x, "objective": y}), {"x": (0., 1.)},
                                     1.2, partition_budget=512, tolerance=.01)
        cells = result.cells
        closest = np.clip(.4, cells["x_lower_unit"], cells["x_upper_unit"])
        true_minimum = (closest - .4) ** 2
        self.assertTrue((cells["lower_bound"] <= true_minimum + 1e-12).all())
        self.assertTrue(result.certificate["epsilon_optimal_under_assumptions"])
        self.assertLess(result.certificate["optimality_gap_bound"], .01)

    def test_bounded_observation_error_and_physical_coordinates(self):
        rng = np.random.default_rng(42)
        z = rng.uniform(size=80)
        frame = pd.DataFrame({"length": 5. + 10.5 * z, "objective": (z - .6) ** 2 + rng.uniform(-.03, .03, len(z))})
        result = bound_optimum_ranges(frame, {"length": (5., 15.5)}, 1.2, error_bound=.03)
        row = result.ranges.iloc[0]
        self.assertLessEqual(row.recommended_lower, 11.3)
        self.assertGreaterEqual(row.recommended_upper, 11.3)

    def test_wrong_assumptions_and_invalid_samples_are_rejected(self):
        frame = pd.DataFrame({"x": [0., 1.], "objective": [0., 2.]})
        with self.assertRaisesRegex(ValueError, "contradict"):
            bound_optimum_ranges(frame, {"x": (0., 1.)}, .1)
        for value in (np.nan, np.inf, -1., 2.):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bound_optimum_ranges(pd.DataFrame({"x": [value], "objective": [0.]}), {"x": (0., 1.)}, 2.)

    def test_partition_covers_original_domain(self):
        lo, hi = partition_unit_domain(3, 37)
        self.assertAlmostEqual(float(np.prod(hi - lo, axis=1).sum()), 1.)
        for point in np.vstack((np.random.default_rng(4).uniform(size=(200, 3)), np.zeros(3), np.ones(3))):
            self.assertTrue(np.any(np.all((lo <= point) & (hi >= point), axis=1)))


class TestRangeEvidenceSafety(unittest.TestCase):
    def _result(self, hf_passed=False, settings=None):
        ranges = pd.DataFrame([
            {"parameter": name, "selected": name == "x", "original_lower": 0., "original_upper": 1.,
             "recommended_lower": .2, "recommended_upper": .4, "range_fraction": .2,
             "best_observed_value": .3, "training_selected": True}
            for name in ("x", "y")
        ])
        return SimpleNamespace(settings=settings or DomainDiscoverySettings(),
                               certificate={"hf_validated": hf_passed, "outside_domain_excluded": True,
                                            "original_boundary_risk": False, "cv_rmse_to_objective_span": .05},
                               recommended_ranges=ranges, parameter_assessment=ranges.copy(),
                               objective_tolerance=.1, partition_cells=pd.DataFrame(), best_observed=pd.Series({"objective": 0.}))

    def test_failed_or_incomplete_hf_preserves_full_ranges(self):
        for passed, complete in ((False, True), (True, False)):
            result = self._result(passed)
            finalize_range_evidence(result, {"x": (0., 1.), "y": (0., 1.)}, pd.DataFrame(), complete)
            self.assertTrue((result.recommended_ranges.recommended_lower == 0.).all())
            self.assertTrue((result.recommended_ranges.recommended_upper == 1.).all())
            self.assertEqual(result.certificate["claim_type"], "original_domain_retained")
            self.assertEqual(result.certificate["training_ready"], complete)

    def test_hf_witness_outside_candidate_range_is_never_lost(self):
        result = self._result(True)
        hf = pd.DataFrame({"x": [.9, .1], "y": [.8, .5], "objective": [-10., -7.]})
        finalize_range_evidence(result, {"x": (0., 1.), "y": (0., 1.)}, hf, True)
        self.assertGreaterEqual(result.recommended_ranges.set_index("parameter").loc["x", "recommended_upper"], .9)
        self.assertEqual(result.best_observed["objective"], -10.)
        self.assertEqual(result.certificate["claim_type"], "hf_supported_empirical_range")
        self.assertTrue(result.recommended_ranges.training_selected.all())

    def test_no_quantile_trimming_of_small_disconnected_pocket(self):
        points = np.concatenate((np.full(999, .2), [.95]))
        lower, upper = _padded_interval(points, 0., 1., .01, .1)
        self.assertLessEqual(lower, .2)
        self.assertGreaterEqual(upper, .95)

    def test_low_sensitivity_is_not_automatically_frozen(self):
        rng = np.random.default_rng(7)
        z = rng.uniform(size=(24, 3))
        frame = pd.DataFrame(z, columns=["x", "y", "q"])
        frame["objective"] = (z[:, 0] - .2) ** 2 + .8 * (z[:, 1] - .7) ** 2
        result = discover_parameter_domain(frame, {name: (0., 1.) for name in frame.columns[:3]},
                                          DomainDiscoverySettings(initial_samples=24, ensemble_size=8, candidate_pool_size=1000))
        self.assertTrue(result.recommended_ranges.training_selected.all())
        low = result.recommended_ranges.loc[~result.recommended_ranges.selected]
        self.assertTrue((low.recommended_lower == 0.).all())
        self.assertTrue((low.recommended_upper == 1.).all())
        self.assertFalse(result.certificate["global_optimum_certified"])

    def test_conditional_bounds_use_hf_not_lf(self):
        result = self._result(False, DomainDiscoverySettings(lipschitz_constant=2.5, partition_budget=128))
        rng = np.random.default_rng(9)
        z = rng.uniform(size=(20, 2))
        hf = pd.DataFrame(z, columns=["x", "y"])
        hf["objective"] = (z[:, 0] - .8) ** 2 + (z[:, 1] - .7) ** 2
        finalize_range_evidence(result, {"x": (0., 1.), "y": (0., 1.)}, hf, True)
        self.assertEqual(result.certificate["claim_type"], "conditional_lipschitz_bound")
        self.assertFalse(result.partition_cells.empty)
        ranges = result.recommended_ranges.set_index("parameter")
        self.assertLessEqual(ranges.loc["x", "recommended_lower"], .8)
        self.assertGreaterEqual(ranges.loc["x", "recommended_upper"], .8)


class TestTwoStageOrchestration(unittest.TestCase):
    def test_target_band_is_covered_without_changing_formal_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            config["frequency"].update(start_ghz=2., stop_ghz=10., export_points=41, training_points=41)
            baseline = {name: float(spec["value"]) for name, spec in parameter_catalog(config).items()}
            bounds = {"Rx": (5., 15.5), "Ry": (5., 12.)}
            objective = MorrisSettings(start_ghz=3.1, stop_ghz=10.6)
            first = CSTMorrisController(config, bounds, baseline, objective)
            second = CSTDomainDiscoveryController(config, bounds, baseline, objective, DomainDiscoverySettings())
            self.assertEqual(config["frequency"]["stop_ghz"], 10.)
            self.assertEqual(first.config["frequency"], second.config["frequency"])
            self.assertEqual(first.config["frequency"]["stop_ghz"], 10.6)
            self.assertGreaterEqual(first.config["frequency"]["export_points"], 44)

    def test_morris_then_domain_with_simulated_worker_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            baseline = {name: float(spec["value"]) for name, spec in parameter_catalog(config).items()}
            bounds = {"Rx": (5., 15.5), "Ry": (5., 12.)}
            objective = MorrisSettings(trajectories=4, levels=6, candidate_trajectories=20,
                                       start_ghz=3.1, stop_ghz=10.)
            frequency = np.linspace(3.1, 10., 21)
            evaluated = set()

            def fake_worker(_campaign, manifest, path, **_kwargs):
                # Reuse the actual manifests/export protocol, replacing ONLY
                # expensive CST evaluation with an explicit analytic fixture.
                updated = manifest.copy()
                for index, task in updated.iterrows():
                    job = Path(directory) / "cst/jobs" / str(task.task_id)
                    if not (job / "s11.csv").exists():
                        evaluated.add(str(task.task_id))
                        job.mkdir(parents=True, exist_ok=True)
                        db = -9. + .08 * (float(task.Rx) - 9.) ** 2 + .03 * (float(task.Ry) - 9.5) ** 2
                        if task.fidelity == "hf":
                            db += .03
                        linear = 10. ** ((db + .05 * np.sin(frequency)) / 20.)
                        pd.DataFrame({"frequency": frequency, "ReS11": linear, "ImS11": np.zeros_like(linear)}).to_csv(job / "s11.csv", index=False)
                    updated.loc[index, "status"] = "completed"
                updated.to_csv(path, index=False)
                return updated

            with patch("windows_cst_runner.controller.CampaignController.run_task_manifest", autospec=True, side_effect=fake_worker):
                first = CSTMorrisController(config, bounds, baseline, objective)
                morris = first.run()
                self.assertEqual(morris.completed_trajectories, 4)
                settings = DomainDiscoverySettings(initial_samples=12, adaptive_rounds=1,
                                                   challenges_per_round=4, hf_validation_samples=4,
                                                   ensemble_size=8, candidate_pool_size=1000)
                events = []
                second = CSTDomainDiscoveryController(config, bounds, baseline, objective, settings,
                                                       morris_result=morris, event_callback=lambda name, payload: events.append(name))
                result = second.run()
                self.assertTrue(result.certificate["campaign_complete"])
                self.assertTrue(result.certificate["hf_validated"])
                self.assertEqual(events.count("domain_completed"), 1)
                self.assertTrue((second.output_dir / "domain_summary.json").exists())
                tasks = pd.read_csv(second.manifest_path)
                self.assertFalse(tasks.task_id.duplicated().any())
                self.assertFalse(tasks.loc[tasks.fidelity == "hf", "paired_lf_task_id"].duplicated().any())
                self.assertFalse((Path(directory) / "data/datasets/lf_dataset.csv").exists())
                before = len(evaluated)
                # A prepare click must not reset statuses or erase infill/HF.
                second.prepare()
                self.assertTrue((pd.read_csv(second.manifest_path).status == "completed").all())
                # Re-analysis reproduces the same result without new simulations.
                replay = second.analyze()
                self.assertEqual(len(evaluated), before)
                pd.testing.assert_frame_equal(result.recommended_ranges, replay.recommended_ranges)
                resumed = second.run(resume=True)
                self.assertEqual(len(evaluated), before)
                self.assertEqual(len(pd.read_csv(second.manifest_path)), len(tasks))
                pd.testing.assert_frame_equal(result.recommended_ranges, resumed.recommended_ranges)


if __name__ == "__main__":
    unittest.main()
