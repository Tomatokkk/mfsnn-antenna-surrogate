import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from linux_mfsnn_trainer.pipeline import INPUT_COLUMNS
from mfsnn.models import MFSNN
from shared.campaign import build_campaign
from shared.config import DEFAULT_CONFIG, load_config
from windows_cst_runner.cst_worker import _parse_touchstone


class TestCampaign(unittest.TestCase):
    def test_manifest_contains_separate_fidelity_and_test_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            config = {
                "project": {"workspace": "runs/test", "seed": 9},
                "sampling": {"lf_designs": 3, "hf_designs": 2, "test_designs": 1},
            }
            path = config_dir / "test.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            loaded = load_config(path)
            manifest = build_campaign(loaded)
            self.assertEqual(len(manifest), 6)
            self.assertEqual((manifest.fidelity == "lf").sum(), 3)
            self.assertEqual((manifest.split == "test").sum(), 1)
            self.assertTrue(manifest.task_id.is_unique)
            self.assertTrue(manifest.W.between(5.0, 10.0).all())
            self.assertTrue(manifest.L.between(28.0, 50.0).all())


class TestTouchstoneContract(unittest.TestCase):
    def test_ri_touchstone_is_converted_to_training_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "s11.s1p"
            target = root / "s11.csv"
            source.write_text("! generated\n# GHz S RI R 50\n2.0 -0.8 0.2\n2.7 0.1 0.7\n", encoding="utf-8")
            job = {
                "design_id": "train_lf_00000",
                "fidelity": "lf",
                "design": {"W": 7.5, "L": 39.0},
            }
            self.assertEqual(_parse_touchstone(source, target, job), 2)
            frame = pd.read_csv(target)
            self.assertEqual(list(frame.columns), ["design_id", "fidelity", "W", "L", "frequency", "ReS11", "ImS11"])
            self.assertAlmostEqual(frame.ReS11.iloc[0], -0.8)


class TestPaperInputShape(unittest.TestCase):
    def test_model_accepts_w_l_and_frequency(self):
        model = MFSNN(input_dim=len(INPUT_COLUMNS))
        self.assertEqual(tuple(model(torch.zeros(5, 3)).shape), (5, 2))


if __name__ == "__main__":
    unittest.main()
