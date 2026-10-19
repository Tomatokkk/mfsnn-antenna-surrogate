"""Candidate budget and immutable training-reuse guards; no CST or training."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from shared.config import DEFAULT_CONFIG
from scripts.run_verified_cpw_workflow import (
    protocol_fingerprint,
    select_diverse_candidates,
    verify_training_reuse,
)


class CandidateDiversityGuards(unittest.TestCase):
    def test_normalizes_both_mm_and_material_dimensions_before_spending_hf_budget(self):
        bounds = {"Rx": [5., 15.], "loss_tangent": [.016, .024]}
        controller = object()
        best = (-12., controller, 1, {"Rx": 10., "loss_tangent": .020})
        near = (-11.9, controller, 2, {"Rx": 10.005, "loss_tangent": .020004})
        material_distinct = (-11.8, controller, 3, {"Rx": 10., "loss_tangent": .020016})
        geometry_distinct = (-11.7, controller, 4, {"Rx": 10.02, "loss_tangent": .020})
        # Raw material differences are tiny, but span the same normalized
        # fraction of their allowed range as the distinct geometry change.
        candidates = [geometry_distinct, near, material_distinct, best]
        selected, report = select_diverse_candidates(candidates, bounds)
        self.assertEqual(selected, [best, material_distinct, geometry_distinct])
        self.assertEqual(candidates, [geometry_distinct, near, material_distinct, best])
        self.assertEqual(report["minimum_normalized_distance"], .001)
        self.assertEqual(report["total_candidates"], 4)
        self.assertEqual(report["selected_candidates"], 3)
        self.assertEqual(report["near_duplicate_candidates"], 1)

    def test_distance_at_threshold_is_retained_and_exact_duplicates_are_removed(self):
        controller = object()
        best = (-12., controller, 1, {"x": .25})
        same = (-11., controller, 2, {"x": .25})
        boundary = (-10., controller, 3, {"x": .375})
        selected, report = select_diverse_candidates(
            [same, boundary, best], {"x": [0., 1.]}, min_normalized_distance=.125)
        self.assertEqual(selected, [best, boundary])
        self.assertEqual(report["near_duplicate_candidates"], 1)

    def test_empty_candidates_are_valid_without_spending_any_budget(self):
        selected, report = select_diverse_candidates([], {"x": [0., 1.]})
        self.assertEqual(selected, [])
        self.assertEqual(report["total_candidates"], 0)
        self.assertEqual(report["selected_candidates"], 0)
        self.assertEqual(report["near_duplicate_candidates"], 0)

    def test_invalid_thresholds_are_rejected(self):
        for threshold in (True, False, None, "0.001", 0., -1., 1e-7,
                          1.000001, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                select_diverse_candidates([], {"x": [0., 1.]}, threshold)

    def test_threshold_range_includes_both_endpoints(self):
        candidates = [(-12., object(), 1, {"x": 0.}),
                      (-11., object(), 2, {"x": 1.})]
        for threshold in (1e-6, 1.):
            with self.subTest(threshold=threshold):
                selected, _ = select_diverse_candidates(candidates, {"x": [0., 1.]}, threshold)
                self.assertEqual(selected, candidates)

    def test_zero_width_and_invalid_bounds_cannot_define_a_normalized_distance(self):
        for bounds in ({"x": [1., 1.]}, {"x": [2., 1.]},
                       {"x": [0., float("inf")]}, {"x": [float("nan"), 1.]}):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                select_diverse_candidates([], bounds)

    def test_candidates_require_exact_complete_finite_in_bounds_parameters(self):
        bounds = {"Rx": [5., 15.], "loss_tangent": [.016, .024]}
        invalid_parameters = [
            {"Rx": 10.},
            {"Rx": 10., "loss_tangent": .02, "unexpected": 1.},
            {"Rx": float("nan"), "loss_tangent": .02},
            {"Rx": 10., "loss_tangent": float("inf")},
            {"Rx": True, "loss_tangent": .02},
            {"Rx": 15.01, "loss_tangent": .02},
        ]
        for parameters in invalid_parameters:
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                select_diverse_candidates([(-12., object(), 1, parameters)], bounds)


class TrainingReuseGuards(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.layout = {"training": self.root / "training", "datasets": self.root / "datasets"}
        for path in self.layout.values():
            path.mkdir()
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        self.config["project"]["workspace"] = str(self.root)
        self.evidence = {"protocol_fingerprint": protocol_fingerprint(self.config),
                         "files": {}, "datasets": {}}
        for key, filename, content in (
                ("model", "mfsnn_model.pt", b"opaque checkpoint fixture, not a trained model"),
                ("test_predictions", "test_predictions.csv", b"design_id,prediction\nfixture,.2\n"),
                ("independent_accuracy", "independent_design_accuracy.json", b'{"fixture_only": true}')):
            path = self.layout["training"] / filename
            path.write_bytes(content)
            self.evidence["files"][key] = {
                "path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest()}
        for filename in ("lf_dataset.csv", "hf_dataset.csv", "test_dataset.csv"):
            content = ("design_id,source\nfixture," + filename + "\n").encode()
            (self.layout["datasets"] / filename).write_bytes(content)
            self.evidence["datasets"][filename] = hashlib.sha256(content).hexdigest()
        self.evidence_path = self.root / "training_reuse_evidence.json"
        self.write_evidence()

    def write_evidence(self):
        self.evidence_path.write_text(json.dumps(self.evidence), encoding="utf-8")

    def test_matching_protocol_artifacts_and_datasets_allow_reuse(self):
        report = verify_training_reuse(self.config, self.layout, self.evidence_path)
        self.assertIsInstance(report, dict)
        self.assertEqual(json.loads(self.evidence_path.read_text(encoding="utf-8")), self.evidence)

    def test_checkpoint_sha_mismatch_rejects_reuse(self):
        self.evidence["files"]["model"]["sha256"] = "0" * 64
        self.write_evidence()
        with self.assertRaises(ValueError):
            verify_training_reuse(self.config, self.layout, self.evidence_path)

    def test_any_changed_dataset_rejects_an_older_checkpoint(self):
        for filename in ("lf_dataset.csv", "hf_dataset.csv", "test_dataset.csv"):
            with self.subTest(filename=filename):
                path = self.layout["datasets"] / filename
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"new_design,changed\n")
                    with self.assertRaises(ValueError):
                        verify_training_reuse(self.config, self.layout, self.evidence_path)
                finally:
                    path.write_bytes(original)

    def test_different_numerical_protocol_rejects_reuse(self):
        changed = copy.deepcopy(self.config)
        changed["frequency"]["export_points"] += 2
        with self.assertRaises(ValueError):
            verify_training_reuse(changed, self.layout, self.evidence_path)

    def test_missing_prediction_or_accuracy_artifact_rejects_reuse(self):
        for key in ("test_predictions", "independent_accuracy"):
            with self.subTest(key=key):
                path = Path(self.evidence["files"][key]["path"])
                content = path.read_bytes()
                try:
                    path.unlink()
                    with self.assertRaises(ValueError):
                        verify_training_reuse(self.config, self.layout, self.evidence_path)
                finally:
                    path.write_bytes(content)

    def test_identical_bytes_outside_the_standard_training_layout_are_rejected(self):
        original = Path(self.evidence["files"]["model"]["path"])
        other = self.root / "some_other_model.pt"
        other.write_bytes(original.read_bytes())
        self.evidence["files"]["model"]["path"] = str(other.resolve())
        self.write_evidence()
        with self.assertRaises(ValueError):
            verify_training_reuse(self.config, self.layout, self.evidence_path)


if __name__ == "__main__":
    unittest.main()
