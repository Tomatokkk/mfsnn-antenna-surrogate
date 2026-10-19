"""Use a PyTorch model inside WSL while keeping the Windows GUI lightweight."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd
from shared.config import antenna_content_fingerprint


def _fingerprint(value: Mapping) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_model_parameters(metadata: Mapping, parameters: Mapping[str, float]) -> Dict[str, float]:
    expected = list(metadata["design_columns"])
    missing = [name for name in expected if name not in parameters]
    extra = [name for name in parameters if name not in expected]
    if missing or extra:
        raise ValueError(f"模型参数不匹配；缺少={missing}，多余={extra}")
    normalized = {}
    bounds = metadata.get("bounds", {})
    for name in expected:
        value = float(parameters[name])
        limits = bounds.get(name)
        if limits and not float(limits[0]) <= value <= float(limits[1]):
            raise ValueError(
                f"{name}={value:g} 超出模型训练范围 [{float(limits[0]):g}, {float(limits[1]):g}]，禁止外推预测"
            )
        normalized[name] = value
    if metadata.get("model_domain"):
        from shared.affine_domain import AffineDomain
        domain = AffineDomain.from_dict(metadata["model_domain"])
        domain.encode([normalized[name] for name in domain.names])
    return normalized


def validate_model_config(metadata: Mapping, config: Mapping) -> None:
    if metadata.get("fidelity") is not None and metadata["fidelity"] != config["fidelity"]:
        raise ValueError("当前LF/HF数值设置与训练模型不同，请加载模型对应的实验配置")
    active_names = list(config["antenna"]["variables"])
    model_names = list(metadata["design_columns"])
    if active_names != model_names:
        raise ValueError(
            f"当前论文参数与模型不兼容；模型需要 {model_names}，当前选择 {active_names}"
        )
    if metadata.get("model_domain") or config.get("model_domain"):
        from shared.affine_domain import AffineDomain
        model_domain, configured = metadata.get("model_domain"), config.get("model_domain")
        if not model_domain or not configured or AffineDomain.from_dict(model_domain).to_dict()["domain_id"] != AffineDomain.from_dict(configured).to_dict()["domain_id"]:
            raise ValueError("当前耦合设计域与模型不兼容，请加载该模型对应的实验配置")
    expected_fingerprint = metadata.get('antenna_content_fingerprint')
    actual_fingerprint = antenna_content_fingerprint(config['antenna'])
    if not expected_fingerprint:
        expected_fingerprint = metadata.get("antenna_fingerprint")
        actual_fingerprint = _fingerprint(config['antenna'])
    if expected_fingerprint and expected_fingerprint != actual_fingerprint:
        raise ValueError("当前天线几何或固定参数与训练模型不同，不能使用该模型")
    model_frequency = metadata.get("frequency", {})
    active_frequency = config["frequency"]
    for key in ("start_ghz", "stop_ghz"):
        if abs(float(model_frequency[key]) - float(active_frequency[key])) > 1e-9:
            raise ValueError("当前仿真频段与训练模型不同，不能使用该模型")


def compare_prediction_to_cst(
    prediction: pd.DataFrame, cst: pd.DataFrame
) -> tuple[pd.DataFrame, Dict[str, object]]:
    prediction_required = {"frequency", "PredReS11", "PredImS11"}
    cst_required = {"frequency", "ReS11", "ImS11"}
    if missing := prediction_required.difference(prediction.columns):
        raise ValueError(f"预测 CSV 缺少列：{sorted(missing)}")
    if missing := cst_required.difference(cst.columns):
        raise ValueError(f"CST CSV 缺少列：{sorted(missing)}")
    pred = prediction.sort_values("frequency").drop_duplicates("frequency")
    actual = cst.sort_values("frequency").drop_duplicates("frequency")
    frequency = pred["frequency"].to_numpy(dtype=float)
    cst_frequency = actual["frequency"].to_numpy(dtype=float)
    if frequency.min() < cst_frequency.min() - 1e-9 or frequency.max() > cst_frequency.max() + 1e-9:
        raise ValueError("CST 频率范围没有覆盖完整模型预测频段")
    cst_real = np.interp(frequency, cst_frequency, actual["ReS11"])
    cst_imag = np.interp(frequency, cst_frequency, actual["ImS11"])
    pred_real = pred["PredReS11"].to_numpy(dtype=float)
    pred_imag = pred["PredImS11"].to_numpy(dtype=float)
    real_error = pred_real - cst_real
    imag_error = pred_imag - cst_imag
    combined = pd.DataFrame(
        {
            "frequency": frequency,
            "PredReS11": pred_real,
            "PredImS11": pred_imag,
            "CSTReS11": cst_real,
            "CSTImS11": cst_imag,
        }
    )
    pred_db = 20.0 * np.log10(np.maximum(np.hypot(pred_real, pred_imag), 1e-12))
    cst_db = 20.0 * np.log10(np.maximum(np.hypot(cst_real, cst_imag), 1e-12))
    combined["PredAbsS11dB"] = pred_db
    combined["CSTAbsS11dB"] = cst_db
    def matching_bandwidth(db_values):
        mask = np.asarray(db_values) <= -10.0
        ranges = []
        start = None
        for index, matched in enumerate(mask):
            if matched and start is None:
                start = index
            if start is not None and (not matched or index == len(mask) - 1):
                end = index if matched and index == len(mask) - 1 else index - 1
                ranges.append([float(frequency[start]), float(frequency[end])])
                start = None
        widths = [upper - lower for lower, upper in ranges]
        return ranges, float(max(widths, default=0.0))

    predicted_ranges, predicted_bandwidth = matching_bandwidth(pred_db)
    cst_ranges, cst_bandwidth = matching_bandwidth(cst_db)
    metrics = {
        "rmse": float(np.sqrt(np.mean(np.concatenate((real_error, imag_error)) ** 2))),
        "mae": float(np.mean(np.abs(np.concatenate((real_error, imag_error))))),
        "rmse_re": float(np.sqrt(np.mean(real_error**2))),
        "rmse_im": float(np.sqrt(np.mean(imag_error**2))),
        "predicted_resonance_ghz": float(frequency[np.argmin(pred_db)]),
        "cst_resonance_ghz": float(frequency[np.argmin(cst_db)]),
        "resonance_error_ghz": float(
            abs(frequency[np.argmin(pred_db)] - frequency[np.argmin(cst_db)])
        ),
        "predicted_minus10db_ranges_ghz": predicted_ranges,
        "cst_minus10db_ranges_ghz": cst_ranges,
        "predicted_max_minus10db_bandwidth_ghz": predicted_bandwidth,
        "cst_max_minus10db_bandwidth_ghz": cst_bandwidth,
        "minus10db_bandwidth_error_ghz": abs(predicted_bandwidth - cst_bandwidth),
    }
    return combined, metrics


def unc_model_path_to_linux(path: str, distribution: str) -> Optional[str]:
    normalized = str(path).replace("/", "\\")
    prefixes = (
        f"\\\\wsl.localhost\\{distribution}\\",
        f"\\\\wsl$\\{distribution}\\",
    )
    for prefix in prefixes:
        if normalized.lower().startswith(prefix.lower()):
            remainder = normalized[len(prefix) :].replace("\\", "/")
            return "/" + remainder.lstrip("/")
    return None


class WSLModelPredictor:
    def __init__(
        self,
        distribution: str,
        project_dir: str,
        model_path: str,
        python_path: Optional[str] = None,
    ):
        self.distribution = str(distribution).strip()
        self.project_dir = str(project_dir).rstrip("/")
        self.model_path = str(model_path).strip()
        self._python_path = str(python_path or "").strip()
        if not self.distribution or not self.project_dir or not self.model_path:
            raise ValueError("请填写 WSL 发行版、Linux 项目目录和模型路径")

    @property
    def python_path(self) -> str:
        return self._python_path or f"{self.project_dir}/.venv-linux/bin/python"

    @property
    def launcher_path(self) -> str:
        return f"{self.project_dir}/linux_train.py"

    def _command(self, *arguments: str) -> list[str]:
        return [
            "wsl.exe",
            "-d",
            self.distribution,
            "--",
            self.python_path,
            self.launcher_path,
            *map(str, arguments),
        ]

    @staticmethod
    def _creation_flags() -> int:
        return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

    def _run(self, command: list[str]) -> str:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=self._creation_flags(),
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            if "No such file or directory" in detail and self.python_path in detail:
                raise RuntimeError(
                    f"WSL Python 不存在：{self.python_path}。请填写实际虚拟环境的 bin/python 路径。"
                )
            raise RuntimeError(f"WSL 模型调用失败：{detail}")
        return result.stdout.strip()

    def inspect_model(self) -> Dict:
        output = self._run(self._command("inspect-model", "--model", self.model_path))
        try:
            return json.loads(output)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"WSL 返回的模型信息无法识别：{output}") from error

    def windows_to_linux_path(self, path: Path) -> str:
        resolved = Path(path).resolve()
        drive = resolved.drive.rstrip(":")
        if len(drive) == 1 and drive.isalpha():
            relative = resolved.as_posix().split(":", 1)[1].lstrip("/")
            return f"/mnt/{drive.lower()}/{relative}"
        raise ValueError(f"预测输出必须位于 Windows 本地盘符中：{resolved}")

    def predict(self, parameters: Mapping[str, float], output_path: Path) -> pd.DataFrame:
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        linux_output = self.windows_to_linux_path(output_path)
        command = self._command("predict", "--model", self.model_path)
        for name, value in parameters.items():
            command.extend(("--param", f"{name}={float(value):.17g}"))
        command.extend(("--output", linux_output))
        self._run(command)
        if not output_path.exists():
            raise FileNotFoundError(f"WSL 没有生成预测文件：{output_path}")
        return pd.read_csv(output_path)
