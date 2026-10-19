import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from shared.affine_domain import AffineDomain, domain_from_config
from sensitivity.fgsa import analyze_fgsa
from sensitivity.performance_domain import confine_domain
from mfsnn.sampling import latin_hypercube_sampling


class TestPaperFGSA(unittest.TestCase):
    def test_nearest_neighbor_relocations_and_threshold_formula(self):
        bounds = {"x": (0., 1.), "y": (0., 1.)}
        x = latin_hypercube_sampling(200, bounds, 17)[list(bounds)].to_numpy()
        y = 3*x[:, 0]-2*x[:, 1]
        result = analyze_fgsa(x, y, bounds)
        expected = np.array([3., -2.])/np.sqrt(13)
        self.assertGreater(abs(result.basis[:, 0] @ expected), .9)
        self.assertGreaterEqual(result.spectrum.spectral_ratio.iloc[result.retained-1], .9-1e-10)
        i = 0
        delta = x[result.neighbors[i]]-x[i]
        expected_row = abs(y[result.neighbors[i]]-y[i])*delta/np.sum(delta**2)
        np.testing.assert_allclose(result.relocation[i], expected_row)
        self.assertGreater(np.count_nonzero(abs(result.basis[:, 0]) > .1), 1)

    def test_no_trained_model_and_unit_scaling(self):
        rng = np.random.default_rng(9)
        x = rng.uniform(size=(80, 3))
        responses = np.column_stack((x[:, 0]+x[:, 1], x[:, 2]**2))
        a = analyze_fgsa(x, responses, {name: (0., 1.) for name in ("a", "b", "c")})
        scaled = x*np.array([1000., .01, 7.])
        b = analyze_fgsa(scaled, responses, {"a": (0., 1000.), "b": (0., .01), "c": (0., 7.)})
        np.testing.assert_allclose(a.eigenvalues, b.eigenvalues, atol=1e-12)
        np.testing.assert_allclose(a.basis, b.basis, atol=1e-12)

    def test_flat_responses_do_not_arbitrarily_delete_variables(self):
        x = np.random.default_rng(3).uniform(size=(20, 4))
        result = analyze_fgsa(x, np.ones((20, 11)), {f"p{i}": (0., 1.) for i in range(4)})
        self.assertFalse(result.informative)
        self.assertEqual(result.retained, 4)

    def test_protected_designs_extend_plane_instead_of_projecting_designs(self):
        rng = np.random.default_rng(21)
        x = rng.uniform(size=(80, 4))
        bounds = {f"p{i}": (0., 1.) for i in range(4)}
        result = analyze_fgsa(x, x[:, 0]+.1*x[:, 1], bounds)
        protected = x[[3, 17]]
        original = result.space(dimensions=1)
        self.assertFalse(original.contains(protected).all())
        extended = result.space(dimensions=1, protected_points=protected)
        self.assertTrue(extended.contains(protected).all())
        self.assertLessEqual(extended.dimensions, 3)
        np.testing.assert_allclose(extended.matrix[:, 0], original.matrix[:, 0])
        np.testing.assert_allclose(extended.decode(extended.encode(protected)), protected, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "bounds"):
            result.space(protected_points=np.full((1, 4), 2.))

    def test_invalid_observations_are_rejected(self):
        x = np.array([[0., 0.], [0., 0.], [1., 1.]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze_fgsa(x, [1., 2., 3.], {"x": (0., 1.), "y": (0., 1.)})
        with self.assertRaises(ValueError):
            analyze_fgsa(np.array([[0., 0.], [.5, .5], [2., 1.]]), [1., 2., 3.], {"x": (0., 1.), "y": (0., 1.)})


class TestCoupledDomain(unittest.TestCase):
    def space(self):
        x = np.random.default_rng(15).uniform(size=(100, 3))
        result = analyze_fgsa(x, x[:, 0]+x[:, 1]-.1*x[:, 2], {name: (0., 1.) for name in ("x", "y", "z")})
        return result.space(dimensions=2)

    def test_sampling_inverse_and_round_trip(self):
        space = self.space()
        points, latent = space.sample(120, 42)
        self.assertTrue(space.contains(points).all())
        self.assertTrue(((points >= 0) & (points <= 1)).all())
        np.testing.assert_allclose(space.encode(points), latent, atol=1e-10)
        clone = AffineDomain.from_dict(space.to_dict())
        np.testing.assert_array_equal(space.sample(20, 17)[0], clone.sample(20, 17)[0])
        normal = np.linalg.svd(space.matrix.T)[2][-1]
        outside = points[0]+.01*normal
        self.assertFalse(space.contains(outside))
        with self.assertRaisesRegex(ValueError, "耦合"):
            space.encode(outside)

    def test_geometry_filter_is_not_silently_ignored(self):
        space = self.space()
        points, _ = space.sample(50, 20, validator=lambda p: p["x"]+p["y"] < .8)
        self.assertTrue((points[:, 0]+points[:, 1] < .8).all())
        with self.assertRaises(ValueError):
            space.sample(1, 20, validator=lambda p: False)

    def test_centered_pca_keeps_every_selected_point_and_intersection(self):
        space = self.space()
        points, z = space.sample(150, 4)
        scores = np.sum((z-np.array([.10, -.08]))**2, axis=1)
        result = confine_domain(space, points, scores, target=.04)
        self.assertTrue(result.report["confinement_applied"])
        chosen = points[result.samples.selected]
        self.assertTrue(result.space.contains(chosen).all())
        fresh, _ = result.space.sample(80, 29)
        self.assertTrue(space.contains(fresh).all())
        np.testing.assert_allclose(result.space.encode(chosen) @ result.pca_basis.T
                                   + (result.space.origin-space.origin) @ np.linalg.pinv(space.matrix).T,
                                   space.encode(chosen), atol=1e-8)

    def test_no_good_or_rank_deficient_samples_keep_reduced_domain(self):
        space = self.space()
        points, _ = space.sample(50, 5)
        result = confine_domain(space, points, np.zeros(50), target=-10)
        self.assertFalse(result.report["confinement_applied"])
        self.assertEqual(result.space.to_dict(), space.to_dict())
        protected = np.zeros(len(points), dtype=bool)
        protected[:2] = True
        result = confine_domain(space, points, np.zeros(50), target=-30, protected=protected)
        self.assertFalse(result.report["confinement_applied"])
        self.assertFalse(result.report["quality_is_target_feasible"])
        self.assertTrue(result.space.contains(points[protected]).all())
        result = confine_domain(space, points[:2], [-12., -13.])
        self.assertEqual(result.report["fallback_reason"], "too_few_quality_samples")

    def test_relative_best_is_not_reported_as_target_feasible(self):
        space = self.space()
        points, _ = space.sample(60, 9)
        result = confine_domain(space, points, np.linspace(-8., -1., 60), selection="top_fraction", fraction=.3)
        self.assertTrue(result.report["confinement_applied"])
        self.assertFalse(result.report["quality_is_target_feasible"])
        self.assertEqual(result.report["target_passed_count"], 0)

    def test_pca_cannot_remove_protected_observation_that_misses_target(self):
        space = self.space()
        points, _ = space.sample(100, 55)
        scores = np.linspace(-20., -1., len(points))
        protected = np.zeros(len(points), dtype=bool)
        protected[-1] = True
        result = confine_domain(space, points, scores, target=-15., protected=protected)
        self.assertTrue(result.report["confinement_applied"])
        self.assertTrue(result.space.contains(points[protected]).all())
        self.assertFalse(result.report["quality_is_target_feasible"])
        self.assertEqual(result.report["protected_count"], 1)
        self.assertFalse(result.samples.target_passed.iloc[-1])
        self.assertTrue(result.samples.selected.iloc[-1])

    def test_tampered_or_outdated_config_is_rejected(self):
        space = self.space()
        payload = space.to_dict()
        payload["origin"][0] += .1
        with self.assertRaises(ValueError):
            AffineDomain.from_dict(payload)
        config = {"model_domain": space.to_dict(), "antenna": {"variables": {name: {"bounds": [0., 1.]} for name in space.names}}}
        domain_from_config(config)
        config["antenna"]["variables"]["x"]["bounds"] = [0., .9]
        with self.assertRaisesRegex(ValueError, "失效"):
            domain_from_config(config)

    def test_restricted_sampling_can_find_a_new_anchor(self):
        space = self.space()
        samples, _ = space.sample(80, 6)
        # Select a noncentral feasible observation and a box excluding origin.
        point = samples[np.argmax(samples[:, 0])]
        limits = {"x": (max(0., point[0]-.12), min(1., point[0]+.12))}
        fresh, _ = space.sample(20, 11, extra_limits=limits)
        self.assertTrue(((fresh[:, 0] >= limits["x"][0]) & (fresh[:, 0] <= limits["x"][1])).all())


if __name__ == "__main__":
    unittest.main()
