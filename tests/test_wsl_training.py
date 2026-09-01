import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from linux_mfsnn_trainer.cli import main
from windows_cst_runner.wsl_trainer import (
    WSLTrainer,
    WSLTrainingSettings,
    windows_to_wsl_path,
    validate_training_datasets,
)


class TestWSLTraining(unittest.TestCase):
    def test_windows_package_path_is_visible_inside_wsl(self):
        converted = windows_to_wsl_path(Path(r"D:\KJJproject\ann_cpw\data\packages\run.tar.gz"))
        self.assertEqual(
            converted,
            "/mnt/d/KJJproject/ann_cpw/data/packages/run.tar.gz",
        )

    def test_training_command_uses_configured_linux_runtime(self):
        trainer = WSLTrainer(
            WSLTrainingSettings(
                "CentOS8",
                "/home/pota/mfsnn-antenna-surrogate",
                "/home/pota/mfsnn-antenna-surrogate/.venv-linux/bin/python",
                "/home/pota/mfsnn-data/ann_cpw",
            )
        )
        command = trainer._command("trainer-doctor")
        self.assertEqual(command[:4], ["wsl.exe", "-d", "CentOS8", "--"])
        self.assertIn("-u", command)
        self.assertEqual(command[-1], "trainer-doctor")

    def test_linux_paths_must_be_absolute(self):
        with self.assertRaisesRegex(ValueError, "绝对 Linux 路径"):
            WSLTrainingSettings("CentOS8", "relative", "/python", "/workspace").validate()

    def test_unpack_with_explicit_workspace_does_not_need_template_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / "data.tar.gz"
            payload = b"design_id,frequency,ReS11,ImS11\nlf_1,2.0,0.1,0.2\n"
            with tarfile.open(package, "w:gz") as archive:
                info = tarfile.TarInfo("data/datasets/lf_dataset.csv")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            destination = root / "workspace"
            self.assertEqual(
                main(["unpack", str(package), "--workspace", str(destination)]), 0
            )
            self.assertTrue((destination / "data/datasets/lf_dataset.csv").is_file())

    def test_partial_dataset_is_rejected_before_wsl_training(self):
        config = {
            "antenna": {"variables": {"Rx": {"bounds": [5.0, 15.5]}}},
            "frequency": {"export_points": 2},
            "sampling": {"lf_designs": 1, "hf_designs": 1, "test_designs": 1},
        }
        with tempfile.TemporaryDirectory() as temporary:
            dataset_dir = Path(temporary)
            complete = (
                "design_id,Rx,frequency,ReS11,ImS11\n"
                "sample_1,10,2.0,0.1,0.2\n"
                "sample_1,10,3.0,0.2,0.1\n"
            )
            for name in ("lf_dataset.csv", "hf_dataset.csv", "test_dataset.csv"):
                (dataset_dir / name).write_text(complete, encoding="utf-8")
            self.assertEqual(
                validate_training_datasets(config, dataset_dir)["hf_dataset.csv"], 1
            )
            (dataset_dir / "test_dataset.csv").write_text(
                complete.splitlines()[0] + "\n" + complete.splitlines()[1] + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "只有 1 个频点"):
                validate_training_datasets(config, dataset_dir)


if __name__ == "__main__":
    unittest.main()
