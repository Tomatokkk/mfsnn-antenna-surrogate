"""Regression coverage for >3 physical AND >3 reduced dimensions, without CST."""

import unittest

import numpy as np

from mfsnn.sampling import latin_hypercube_sampling
from scripts.validate_paper_dimensions import analytic_fixture, check_case
from sensitivity.fgsa import analyze_fgsa
from sensitivity.paper_controller import PaperDomainSettings


class TestPaperDimensions(unittest.TestCase):
    def test_nine_and_fifteen_parameter_automatic_pipeline(self):
        for dimensions in (9, 15):
            with self.subTest(dimensions=dimensions):
                result = check_case(dimensions, seed=0)
                self.assertTrue(result["all_invariants_passed"])
                self.assertTrue(result["pca_applied"])
                self.assertGreater(result["retained_dimensions"], 3)

    def test_full_nine_and_fifteen_dimensional_pca_and_sampling(self):
        for dimensions in (9, 15):
            with self.subTest(dimensions=dimensions):
                result = check_case(dimensions, seed=4, threshold=1.)
                self.assertEqual(result["retained_dimensions"], dimensions)
                self.assertTrue(result["all_invariants_passed"])
                self.assertTrue(result["pca_applied"])

    def test_all_response_information_absent_keeps_all_fifteen_parameters(self):
        bounds, _ = analytic_fixture(15)
        x = latin_hypercube_sampling(50, bounds, 3)[list(bounds)].to_numpy()
        result = analyze_fgsa(x, np.ones((50, 41)), bounds)
        self.assertFalse(result.informative)
        self.assertEqual(result.retained, 15)
        self.assertEqual(result.space().matrix.shape, (15, 15))

    def test_sample_minimum_depends_on_original_dimension(self):
        bounds, response = analytic_fixture(15)
        PaperDomainSettings(fgsa_samples=16).validate(bounds)
        with self.assertRaisesRegex(ValueError, "参数数"):
            PaperDomainSettings(fgsa_samples=15).validate(bounds)
        x = latin_hypercube_sampling(15, bounds, 5)[list(bounds)].to_numpy()
        with self.assertRaisesRegex(ValueError, "n\\+1"):
            analyze_fgsa(x, response(x), bounds)


if __name__ == "__main__":
    unittest.main()
