"""Coordinate sensitivity analysis and reproducible result artifacts."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Mapping, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from optimization.surrogate import SurrogateInterface
from shared.config import initialize_workspace

from .analyzer import SensitivityAnalyzer, SensitivityResult, SensitivitySettings


EventCallback = Callable[[str, object], None]


def _json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class SensitivityController:
    def __init__(
        self,
        config: Mapping,
        surrogate: SurrogateInterface,
        settings: SensitivitySettings,
        event_callback: Optional[EventCallback] = None,
    ):
        self.config = config
        self.surrogate = surrogate
        self.settings = settings
        self.event_callback = event_callback or (lambda _event, _payload: None)
        layout = initialize_workspace(config)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.output_dir = layout["sensitivity"] / timestamp
        suffix = 1
        while self.output_dir.exists():
            self.output_dir = layout["sensitivity"] / f"{timestamp}_{suffix:02d}"
            suffix += 1
        self.output_dir.mkdir(parents=True)
        self.log_path = self.output_dir / "sensitivity_log.txt"
        self.stop_event = threading.Event()
        self.result: Optional[SensitivityResult] = None

    def _emit(self, event: str, payload) -> None:
        self.event_callback(event, payload)

    def log(self, message: str) -> None:
        text = f"[{time.strftime('%H:%M:%S')}] {message}"
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
        self._emit("log", text)

    def stop(self) -> None:
        self.stop_event.set()
        self.log("已请求停止；当前模型批次完成后停止")

    def run(self) -> SensitivityResult:
        self.log(f"加载代理模型：{self.surrogate.metadata.get('model_path')}")
        self.log(
            f"开始分析：metric={self.settings.metric}, base={self.settings.base_samples}, "
            f"screening={self.settings.screening_samples}, seed={self.settings.random_seed}"
        )
        self._save_config()
        analyzer = SensitivityAnalyzer(self.surrogate, self.settings)

        def progress(stage, current, total, message):
            self._emit(
                "progress",
                {"stage": stage, "current": current, "total": total, "message": message},
            )

        self.result = analyzer.run(progress, self.stop_event)
        self._save_result(self.result)
        top = self.result.parameter_sensitivity.iloc[0]
        self.log(
            f"分析完成：最敏感参数 {top['parameter']}，重要度 {top['importance_percent']:.2f}%"
        )
        self.log(f"结果目录：{self.output_dir}")
        self._emit("completed", self.result)
        return self.result

    def _save_config(self) -> None:
        payload = {
            "schema_version": 1,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model_path": self.surrogate.metadata.get("model_path"),
            "model_version": self.surrogate.metadata.get("model_version", "unknown"),
            "model_metadata": dict(self.surrogate.metadata),
            "sensitivity": self.settings.to_dict(),
        }
        with (self.output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)

    def _save_result(self, result: SensitivityResult) -> None:
        result.parameter_sensitivity.to_csv(
            self.output_dir / "parameter_sensitivity.csv", index=False
        )
        result.active_directions.to_csv(
            self.output_dir / "active_directions.csv", index=False
        )
        result.frequency_sensitivity.to_csv(
            self.output_dir / "frequency_sensitivity.csv", index=False
        )
        result.elite_ranges.to_csv(self.output_dir / "suggested_ranges.csv", index=False)
        result.elite_candidates.to_csv(self.output_dir / "elite_candidates.csv", index=False)
        selected = result.active_directions[result.active_directions["selected"]]
        summary = {
            "most_sensitive_parameter": str(result.parameter_sensitivity.iloc[0]["parameter"]),
            "selected_active_dimensions": int(len(selected)),
            "model_batch_requests": int(result.model_batch_requests),
            "design_curves_predicted": int(result.design_curves_predicted),
            "elapsed_seconds": float(result.elapsed_seconds),
            "range_warning": (
                "suggested_ranges.csv is a data-driven region of interest, not a proof that the "
                "global optimum lies inside it; validate with CST and retain exploration samples."
            ),
        }
        with (self.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        self._plot(result)

    def _plot(self, result: SensitivityResult) -> None:
        parameters = result.parameter_sensitivity.sort_values("importance")
        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.barh(parameters["parameter"], parameters["importance_percent"], color="#1261a0")
        axis.set_xlabel("Global importance (%)")
        axis.set_title("S11 Parameter Sensitivity")
        axis.grid(axis="x", alpha=0.25)
        figure.tight_layout()
        figure.savefig(self.output_dir / "parameter_importance.png", dpi=180)
        plt.close(figure)

        frequency = result.frequency_sensitivity
        figure, axis = plt.subplots(figsize=(9, 4.8))
        for name in result.settings.parameter_bounds or {}:
            axis.plot(frequency["frequency_ghz"], frequency[f"{name}_share"], label=name)
        axis.set_xlabel("Frequency (GHz)")
        axis.set_ylabel("Relative sensitivity share")
        axis.set_title("Frequency-dependent S11 Sensitivity")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(self.output_dir / "frequency_sensitivity.png", dpi=180)
        plt.close(figure)
