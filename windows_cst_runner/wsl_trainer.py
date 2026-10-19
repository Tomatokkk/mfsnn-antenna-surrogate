"""Run the Linux MFSNN training pipeline from the Windows desktop app."""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import numpy as np

from shared.config import independent_test_required


def validate_training_datasets(config: dict, dataset_dir: Path) -> dict[str, int]:
    """Reject partial or structurally incompatible CST datasets before training."""

    variables = list(config["antenna"]["variables"])
    expected_points = int(config["frequency"]["export_points"])
    expected_designs = {
        "lf_dataset.csv": int(config["sampling"]["lf_designs"]),
        "hf_dataset.csv": int(config["sampling"]["hf_designs"]),
    }
    if independent_test_required(config):
        expected_designs["test_dataset.csv"] = int(config["sampling"]["test_designs"])
    required = {"design_id", *variables, "frequency", "ReS11", "ImS11"}
    summary = {}
    for filename, expected_count in expected_designs.items():
        path = Path(dataset_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f"当前工作目录缺少训练数据：{filename}")
        frame = pd.read_csv(path)
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{filename} 缺少列：{sorted(missing)}")
        if frame[list(required)].isna().any().any():
            raise ValueError(f"{filename} 包含空值，不能训练")
        if not np.isfinite(frame[list(required-{"design_id"})].to_numpy(float)).all():
            raise ValueError(f"{filename} 包含非有限数值，不能训练")
        design_count = int(frame["design_id"].nunique())
        if design_count != expected_count:
            raise ValueError(
                f"{filename} 只有 {design_count} 个完整设计，配置要求 {expected_count} 个"
            )
        counts = frame.groupby("design_id")["frequency"].nunique()
        incomplete = counts[counts != expected_points]
        if not incomplete.empty:
            design_id = str(incomplete.index[0])
            raise ValueError(
                f"{filename} 的 {design_id} 只有 {int(incomplete.iloc[0])} 个频点，"
                f"配置要求 {expected_points} 个"
            )
        if frame.duplicated(["design_id", "frequency"]).any():
            raise ValueError(f"{filename} 包含重复的设计/频率记录")
        summary[filename] = design_count
    return summary


def windows_to_wsl_path(path: Path) -> str:
    """Translate a local drive path into the path exposed by WSL2."""

    resolved = Path(path).expanduser().resolve()
    drive = resolved.drive.rstrip(":")
    if len(drive) != 1 or not drive.isalpha():
        raise ValueError(f"数据包必须位于 Windows 本地盘符中：{resolved}")
    relative = resolved.as_posix().split(":", 1)[1].lstrip("/")
    return f"/mnt/{drive.lower()}/{relative}"


@dataclass(frozen=True)
class WSLTrainingSettings:
    distribution: str
    project_dir: str
    python_path: str
    workspace: str

    def validate(self) -> "WSLTrainingSettings":
        if not self.distribution.strip():
            raise ValueError("请填写 WSL 发行版")
        for label, value in (
            ("Linux 项目目录", self.project_dir),
            ("Linux Python 路径", self.python_path),
            ("Linux 训练工作区", self.workspace),
        ):
            if not value.strip().startswith("/"):
                raise ValueError(f"{label}必须是绝对 Linux 路径：{value}")
        return self


@dataclass(frozen=True)
class WSLTrainingResult:
    package_path: Path
    workspace: str
    config_path: str
    model_path: str


class WSLTrainer:
    """Orchestrate unpacking and training without embedding PyTorch in the GUI."""

    def __init__(
        self,
        settings: WSLTrainingSettings,
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        self.settings = settings.validate()
        self.log_callback = log_callback or (lambda _message: None)
        self._stop = threading.Event()
        self._process: Optional[subprocess.Popen] = None

    @property
    def launcher_path(self) -> str:
        return f"{self.settings.project_dir.rstrip('/')}/linux_train.py"

    @staticmethod
    def _creation_flags() -> int:
        return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

    def _command(self, *arguments: str) -> list[str]:
        return [
            "wsl.exe",
            "-d",
            self.settings.distribution,
            "--",
            self.settings.python_path,
            "-u",
            self.launcher_path,
            *map(str, arguments),
        ]

    def request_stop(self) -> None:
        self._stop.set()
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()

    def _run_stage(self, label: str, *arguments: str) -> list[str]:
        if self._stop.is_set():
            raise RuntimeError("训练已由用户停止")
        self.log_callback(f"[{label}] 开始")
        process = subprocess.Popen(
            self._command(*arguments),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=self._creation_flags(),
        )
        self._process = process
        output_lines = []
        assert process.stdout is not None
        for line in iter(process.stdout.readline, ""):
            text = line.rstrip()
            if text:
                output_lines.append(text)
                self.log_callback(text)
            if self._stop.is_set() and process.poll() is None:
                process.terminate()
        return_code = process.wait()
        self._process = None
        if self._stop.is_set():
            raise RuntimeError("训练已由用户停止")
        if return_code != 0:
            raise RuntimeError(f"{label}失败（退出码 {return_code}），请查看上方训练日志")
        self.log_callback(f"[{label}] 完成")
        return output_lines

    def check_environment(self) -> dict:
        import json

        lines = self._run_stage("环境检查", "trainer-doctor")
        for line in reversed(lines):
            try:
                result = json.loads(line)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(result, dict) and result.get("status") == "ok":
                return result
        raise RuntimeError("训练环境检查没有返回可识别的结果")

    def train(self, package_path: Path, required_features=()) -> WSLTrainingResult:
        package = Path(package_path).expanduser().resolve()
        if not package.is_file():
            raise FileNotFoundError(f"训练数据包不存在：{package}")
        if required_features:
            supported = self.check_environment().get("features", [])
            if not set(required_features).issubset(supported):
                raise RuntimeError("WSL训练端不支持耦合降维域，请先更新Linux项目到本次版本；不会按独立参数域错误训练")
        linux_package = windows_to_wsl_path(package)
        workspace = self.settings.workspace.rstrip("/")
        config_path = f"{workspace}/configs/active_experiment.json"
        model_path = f"{workspace}/training/outputs/mfsnn_model.pt"
        self._run_stage(
            "导入数据包", "unpack", linux_package, "--workspace", workspace
        )
        self._run_stage(
            "训练 MFSNN", "train", "--config", config_path, "--workspace", workspace
        )
        return WSLTrainingResult(package, workspace, config_path, model_path)
