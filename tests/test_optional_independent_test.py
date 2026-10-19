"""An explicit collection budget can omit a separate HF test campaign."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from shared.affine_domain import AffineDomain
from shared.campaign import build_campaign
from shared.config import DEFAULT_CONFIG, load_config, save_config, validate_config, variable_bounds


class TestOptionalIndependentTest(unittest.TestCase):
    def config(self, directory=None):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["sampling"].update(lf_designs=2, hf_designs=1, test_designs=0)
        if directory is not None:
            config["project"]["workspace"] = directory
        return config

    def test_zero_test_requires_explicit_opt_out(self):
        for evaluation in (None, {}, {"independent_test_required": True}):
            config = self.config()
            if evaluation is None:
                config.pop("evaluation", None)
            else:
                config["evaluation"] = evaluation
            with self.subTest(evaluation=evaluation), self.assertRaisesRegex(
                ValueError, "zero requires evaluation.independent_test_required=false"
            ):
                validate_config(config)

    def test_only_literal_boolean_can_disable_requirement(self):
        for invalid in (0, 1, "false", "true", None, []):
            config = self.config()
            config["evaluation"]["independent_test_required"] = invalid
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "must be a boolean"):
                validate_config(config)
        config["evaluation"] = False
        with self.assertRaisesRegex(ValueError, "evaluation must be an object"):
            validate_config(config)

    def test_lf_hf_remain_positive_and_test_never_negative(self):
        for name in ("lf_designs", "hf_designs", "test_designs"):
            config = self.config()
            config["evaluation"]["independent_test_required"] = False
            config["sampling"][name] = -1 if name == "test_designs" else 0
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"sampling.{name}"):
                validate_config(config)

    def test_opt_out_round_trips_without_inserting_test_data(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config["evaluation"]["independent_test_required"] = False
            path = Path(directory) / "collection.json"
            save_config(config, path)
            loaded = load_config(path)
            self.assertIs(loaded["evaluation"]["independent_test_required"], False)
            self.assertEqual(loaded["sampling"]["test_designs"], 0)

    def test_default_campaign_keeps_independent_test(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config["sampling"]["test_designs"] = 1
            validate_config(config)
            manifest = build_campaign(config)
            self.assertEqual(len(manifest), 4)
            self.assertEqual(manifest["split"].value_counts().to_dict(), {"train": 3, "test": 1})
            self.assertEqual(manifest.loc[manifest["split"] == "test", "fidelity"].tolist(), ["hf"])

    def test_direct_campaign_cannot_bypass_explicit_opt_out(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "requires evaluation.independent_test_required=false"):
                build_campaign(self.config(directory))

    def test_lhs_campaign_skips_zero_count_and_reloads_same_manifest(self):
        from shared.campaign import _sample_feasible_designs

        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config["evaluation"]["independent_test_required"] = False
            validate_config(config)
            with patch("shared.campaign._sample_feasible_designs", wraps=_sample_feasible_designs) as sample:
                manifest = build_campaign(config)
            self.assertEqual([call.args[0] for call in sample.call_args_list], [2, 1])
            self.assertEqual(len(manifest), 3)
            self.assertEqual(set(manifest["split"]), {"train"})
            self.assertEqual(manifest["fidelity"].value_counts().to_dict(), {"lf": 2, "hf": 1})
            self.assertEqual(manifest["design_id"].tolist(),
                             ["train_lf_00000", "train_lf_00001", "train_hf_00002"])
            metadata = json.loads((Path(directory) / "data/campaign/campaign.json").read_text())
            self.assertIs(metadata["evaluation"]["independent_test_required"], False)
            pd.testing.assert_series_equal(manifest["task_id"], build_campaign(config)["task_id"])
            self.assertFalse((Path(directory) / "data/datasets/test_dataset.csv").exists())

    def test_affine_campaign_skips_zero_count_sampler(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config["evaluation"]["independent_test_required"] = False
            config["schema_version"] = 3
            bounds = np.array(list(variable_bounds(config).values()))
            matrix = np.zeros((4, 2))
            matrix[:2, :] = np.diag((bounds[:2, 1] - bounds[:2, 0]))
            space = AffineDomain(
                names=list(variable_bounds(config)), physical_bounds=bounds,
                origin=bounds.mean(axis=1), matrix=matrix,
                latent_bounds=np.array([[-.5, .5], [-.5, .5]]),
                lhs=np.vstack((np.eye(2), -np.eye(2))), rhs=np.full(4, .5), anchor=np.zeros(2),
            )
            config["model_domain"] = space.to_dict()
            validate_config(config)
            sampler = SimpleNamespace(names=space.names, sample=Mock(wraps=space.sample))
            with patch("shared.campaign.domain_from_config", return_value=sampler):
                manifest = build_campaign(config)
            self.assertEqual([call.args[0] for call in sampler.sample.call_args_list], [2, 1])
            self.assertEqual(len(manifest), 3)
            self.assertTrue(space.contains(manifest[space.names].to_numpy()).all())
            self.assertNotIn("test", manifest["split"].tolist())


if __name__ == "__main__":
    unittest.main()
