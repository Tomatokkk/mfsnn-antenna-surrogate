import copy
import tempfile
import unittest

import numpy as np
import pandas as pd

from shared.config import DEFAULT_CONFIG, parameter_catalog
from shared.constraints import design_validator
from sensitivity.engineering_domain import EngineeringDomain, assess_diminishing_returns, s11_power_floor_assessment
from sensitivity.domain_controller import CSTDomainDiscoveryController
from sensitivity.domain_discovery import DomainDiscoverySettings
from sensitivity.morris import MorrisSettings


class TestEngineeringDomain(unittest.TestCase):
    def test_finite_defaults_and_expansion_need_engineering_basis(self):
        initial = {"length": (1., 10.)}
        domain = EngineeringDomain.from_config(initial, {})
        self.assertEqual(domain.hard_bounds, initial)
        policy = {"engineering_domain": {"schema_version": 1, "hard_bounds": {"length": [1., 30.]}}}
        with self.assertRaisesRegex(ValueError, "bound_reasons"):
            EngineeringDomain.from_config(initial, policy)
        policy["engineering_domain"]["bound_reasons"] = {"length": "User-approved 30 mm packaging budget"}
        self.assertTrue(EngineeringDomain.from_config(initial, policy).expanded)

    def test_no_infinite_or_accidentally_shrunken_engineering_domain(self):
        for cap in ([0., np.inf], [2., 9.], [0., np.nan], [10., 1.]):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                EngineeringDomain.from_config({"x": (1., 10.)}, {
                    "engineering_domain": {"schema_version": 1, "hard_bounds": {"x": cap}, "bound_reasons": {"x": "test"}}
                })

    def test_current_cpw_has_provable_board_width_cap(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        baseline = {name: float(spec["value"]) for name, spec in parameter_catalog(config).items()}
        domain = EngineeringDomain.from_config({"Rx": (5., 12.)}, {
            "engineering_domain": {"schema_version": 1, "hard_bounds": {"Rx": [5., 25.]},
                                   "bound_reasons": {"Rx": "Explicit user exploration budget, subject to board envelope"}}
        }).apply_cpw_envelope(config, baseline)
        self.assertEqual(domain.hard_bounds["Rx"], (5., 15.5))
        self.assertEqual(domain.geometric_caps["Rx"], 15.5)
        validator = design_validator(config)
        self.assertTrue(validator(baseline))
        self.assertFalse(validator({**baseline, "Rx": 20.}))

    def test_wider_second_domain_does_not_reuse_initial_morris_ranking(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["engineering_domain"] = {"schema_version": 1, "hard_bounds": {"g": [.15, .55]},
                                        "bound_reasons": {"g": "Approved geometry exploration range"}}
        baseline = {name: float(spec["value"]) for name, spec in parameter_catalog(config).items()}
        with tempfile.TemporaryDirectory() as directory:
            config["project"]["workspace"] = directory
            controller = CSTDomainDiscoveryController(config, {"g": (.25, .35)}, baseline, MorrisSettings(),
                                                       DomainDiscoverySettings(initial_samples=12, candidate_pool_size=1000, ensemble_size=8),
                                                       morris_result=type("Prior", (), {"parameter_sensitivity": pd.DataFrame({"parameter": ["g"]})})())
            self.assertEqual(controller.parameter_bounds["g"], (.15, .55))
            self.assertIsNone(controller.morris_result)
            self.assertFalse(controller.morris_prior_same_domain)
            manifest = controller.prepare()
            self.assertTrue(((manifest.g < .25) | (manifest.g > .35)).any())


class TestEngineeringStoppingRules(unittest.TestCase):
    def test_reflected_power_units_and_near_ideal_floor(self):
        for db, power in ((-10., .1), (-20., .01), (-30., .001), (-50., .00001)):
            result = s11_power_floor_assessment(db, error_bound_db=0.)
            self.assertAlmostEqual(result["observed_reflected_fraction"], power)
        self.assertTrue(s11_power_floor_assessment(-31., error_bound_db=.2)["stop_supported"])
        self.assertFalse(s11_power_floor_assessment(-30., error_bound_db=.2)["stop_supported"])
        self.assertFalse(s11_power_floor_assessment(-50.)["stop_supported"])
        self.assertFalse(s11_power_floor_assessment(.1, error_bound_db=0.)["stop_supported"])

    def test_tiny_local_gain_cannot_certify_unseen_tail(self):
        x = np.array([5., 10., 15., 20.])
        phi = .2 - .000001 * x - .15 * np.exp(-(x - 45.) ** 2)
        result = assess_diminishing_returns(x, phi, 50., .001)
        self.assertTrue(result["observed_plateau"])
        self.assertFalse(result["auto_cut_allowed"])
        self.assertLess(.2 - .000001*45 - .15, phi[-1] - .14)

    def test_conditional_finite_tail_bound_is_conservative_under_noise(self):
        for seed in range(10):
            rng = np.random.default_rng(seed)
            x = np.array([10., 20., 30., 40.])
            eta = 1e-5
            y = np.exp(-.2 * x) + rng.uniform(-eta, eta, len(x))
            result = assess_diminishing_returns(x, y, 50., .01, eta,
                                                "Analytic exp(-.2 L) has a convex decreasing tail")
            actual_remaining = np.exp(-.2*x[-1]) - np.exp(-.2*50.)
            self.assertGreaterEqual(result["remaining_improvement_bound"], actual_remaining)
            self.assertTrue(result["auto_cut_allowed"])

    def test_infinite_tail_needs_more_than_a_finite_secant(self):
        with self.assertRaises(ValueError):
            assess_diminishing_returns([5., 10.], [.2, .19999], float("inf"), .001)

    def test_false_convex_tail_claim_contradicting_observations_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "decreasing marginal"):
            assess_diminishing_returns([0., 1., 2.], [.5, .49, .1], 3., .01,
                                       convex_decreasing_tail_basis="Claim requiring independent proof")

    def test_error_bound_claim_requires_source(self):
        with self.assertRaisesRegex(ValueError, "error_bound_basis"):
            EngineeringDomain.from_config({"x": (0., 1.)}, {
                "engineering_domain": {"schema_version": 1, "hf_error_bound_db": .2}
            })


if __name__ == "__main__":
    unittest.main()
