"""Pre-model Morris screening driven directly by low-fidelity CST runs."""

from __future__ import annotations

import copy
import ast
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from shared.config import (
    PAPER_ANTENNA1_NAME,
    apply_parameter_selection,
    initialize_workspace,
    parameter_catalog,
)
from windows_cst_runner.controller import CampaignController

from .morris import (
    MorrisResult,
    MorrisSettings,
    analyze_morris_results,
    generate_morris_design,
)


EventCallback = Callable[[str, object], None]

PAPER_ANTENNA1_SCREENING_CONSTRAINTS = (
    "w0/2 + g + Gx <= board_width/2",
    "Gy + H1 + g + 2*Ry <= board_length",
    "w1 <= Gx",
)


_ARITHMETIC = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}
_COMPARISONS = {
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b,
}


def _evaluate_constraint(expression: str, values: Mapping[str, float]) -> bool:
    """Evaluate a deliberately small arithmetic/comparison expression."""

    tree = ast.parse(str(expression), mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in values:
            return float(values[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            return _ARITHMETIC[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return all(bool(evaluate(value)) for value in node.values)
        if isinstance(node, ast.Compare):
            left = evaluate(node.left)
            for operator, comparator in zip(node.ops, node.comparators):
                right = evaluate(comparator)
                function = _COMPARISONS.get(type(operator))
                if function is None or not function(left, right):
                    return False
                left = right
            return True
        raise ValueError(f"Unsupported screening constraint: {expression!r}")

    return bool(evaluate(tree))


def build_screening_config(
    config: Mapping,
    parameter_bounds: Mapping[str, Sequence[float]],
    baseline_parameters: Mapping[str, float],
) -> Dict:
    prepared = copy.deepcopy(dict(config))
    catalog = parameter_catalog(prepared)
    selections = {}
    for name, spec in catalog.items():
        selected = name in parameter_bounds
        selections[name] = {
            "selected": selected,
            "value": float(baseline_parameters.get(name, spec["value"])),
            "bounds": list(parameter_bounds[name]) if selected else None,
        }
    apply_parameter_selection(prepared, selections)
    return prepared


class CSTMorrisController:
    def __init__(
        self,
        config: Mapping,
        parameter_bounds: Mapping[str, Sequence[float]],
        baseline_parameters: Mapping[str, float],
        settings: MorrisSettings,
        event_callback: Optional[EventCallback] = None,
    ):
        settings.validate(parameter_bounds)
        self.original_config = config
        self.parameter_bounds = {
            name: (float(limits[0]), float(limits[1]))
            for name, limits in parameter_bounds.items()
        }
        self.baseline_parameters = {
            name: float(value) for name, value in baseline_parameters.items()
        }
        self.settings = settings
        self.event_callback = event_callback or (lambda _event, _payload: None)
        self.config = build_screening_config(
            config, self.parameter_bounds, self.baseline_parameters
        )
        layout = initialize_workspace(self.config)
        payload = {
            "antenna": self.config["antenna"],
            "frequency": self.config["frequency"],
            "lf": self.config["fidelity"]["lf"],
            "settings": settings.to_dict(),
            "bounds": self.parameter_bounds,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.fingerprint = hashlib.sha256(encoded).hexdigest()
        self.root = layout["sensitivity"]
        self.output_dir = self._resolve_output_dir()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.output_dir / "morris_manifest.csv"
        self.log_path = self.output_dir / "morris_screening_log.txt"
        self.stop_event = threading.Event()
        self.result: Optional[MorrisResult] = None
        self.campaign = CampaignController(
            self.config,
            progress_callback=lambda message, current, total: self._emit(
                "progress",
                {"message": message, "current": current, "total": total},
            ),
            log_callback=self.log,
        )

    def _resolve_output_dir(self) -> Path:
        pointer = self.root / "active_morris.json"
        if pointer.exists():
            try:
                value = json.loads(pointer.read_text(encoding="utf-8"))
                path = Path(value["output_dir"])
                if value.get("fingerprint") == self.fingerprint and path.is_dir():
                    return path
            except (OSError, ValueError, KeyError):
                pass
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = self.root / f"morris_{timestamp}"
        suffix = 1
        while path.exists():
            path = self.root / f"morris_{timestamp}_{suffix:02d}"
            suffix += 1
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(
            json.dumps(
                {"fingerprint": self.fingerprint, "output_dir": str(path)},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return path

    def _emit(self, event: str, payload) -> None:
        self.event_callback(event, payload)

    def log(self, message: str) -> None:
        text = f"[{time.strftime('%H:%M:%S')}] {message}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
        self._emit("log", text)

    def prepare(self, overwrite: bool = False) -> pd.DataFrame:
        if self.manifest_path.exists() and not overwrite:
            return pd.read_csv(self.manifest_path)
        constraints = list(
            self.config.get("antenna", {}).get("screening", {}).get("constraints", [])
        )
        if (
            not constraints
            and self.config.get("antenna", {}).get("name") == PAPER_ANTENNA1_NAME
        ):
            # Existing workspaces created before v2.8.0 do not yet contain the
            # screening section.  Preserve safe CPW envelopes without forcing
            # users to recreate their workspace recipe.
            constraints = list(PAPER_ANTENNA1_SCREENING_CONSTRAINTS)
        validator = None
        if constraints:
            fixed = dict(self.config["antenna"].get("fixed", {}))

            def validator(design):
                values = {**fixed, **self.baseline_parameters, **design}
                return all(_evaluate_constraint(expression, values) for expression in constraints)

        manifest = generate_morris_design(
            self.parameter_bounds, self.settings, validator=validator
        )
        manifest.to_csv(self.manifest_path, index=False)
        payload = {
            "schema_version": 1,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "fingerprint": self.fingerprint,
            "parameter_bounds": self.parameter_bounds,
            "baseline_parameters": self.baseline_parameters,
            "settings": self.settings.to_dict(),
            "required_cst_runs": int(len(manifest)),
            "note": "This is pre-model LF screening; it is not a training dataset.",
        }
        (self.output_dir / "config.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.log(
            f"已生成 Morris 筛选任务：{self.settings.trajectories} 条轨迹，"
            f"{len(self.parameter_bounds)} 个参数，共 {len(manifest)} 次 LF"
        )
        self._emit("prepared", {"manifest": manifest, "output_dir": self.output_dir})
        return manifest

    def build_preview(self) -> Dict:
        self.prepare()
        result = self.campaign.build_preview()
        self._emit("preview_built", result)
        return result

    def approve_preview(self) -> Path:
        path = self.campaign.approve_preview()
        self._emit("preview_approved", str(path))
        return path

    def run(self, resume: bool = True) -> MorrisResult:
        manifest = self.prepare()
        updated = self.campaign.run_task_manifest(
            manifest, self.manifest_path, resume=resume, require_calibration=False
        )
        if self.campaign.stop_requested:
            raise InterruptedError("CST 敏感度筛选已安全停止，可稍后续跑")
        return self.analyze(updated)

    def analyze(self, manifest: Optional[pd.DataFrame] = None) -> MorrisResult:
        manifest = manifest if manifest is not None else pd.read_csv(self.manifest_path)
        frames = []
        layout = initialize_workspace(self.config)
        for task in manifest.to_dict("records"):
            path = layout["cst_jobs"] / str(task["task_id"]) / "s11.csv"
            if path.exists():
                frame = pd.read_csv(path)
                if "design_id" not in frame:
                    frame.insert(0, "design_id", str(task["design_id"]))
                frames.append(frame)
        if not frames:
            raise FileNotFoundError("尚未找到任何 Morris CST 输出，请先运行 LF 筛选")
        curves = pd.concat(frames, ignore_index=True)
        curves.to_csv(self.output_dir / "morris_s11_curves.csv", index=False)
        self.result = analyze_morris_results(
            manifest, curves, list(self.parameter_bounds), self.settings
        )
        self._save_result(self.result)
        top = self.result.parameter_sensitivity.iloc[0]
        self.log(
            f"筛选完成：最敏感参数 {top['parameter']}，Morris 重要度 "
            f"{top['importance_percent']:.2f}%"
        )
        self._emit("completed", self.result)
        return self.result

    def _save_result(self, result: MorrisResult) -> None:
        result.parameter_sensitivity.to_csv(
            self.output_dir / "morris_parameter_sensitivity.csv", index=False
        )
        result.elementary_effects.to_csv(
            self.output_dir / "morris_elementary_effects.csv", index=False
        )
        result.frequency_sensitivity.to_csv(
            self.output_dir / "morris_frequency_sensitivity.csv", index=False
        )
        summary = {
            "most_sensitive_parameter": str(result.parameter_sensitivity.iloc[0]["parameter"]),
            "completed_trajectories": int(result.completed_trajectories),
            "analyzed_designs": int(result.analyzed_designs),
            "recommended_parameters": result.parameter_sensitivity.loc[
                result.parameter_sensitivity["recommendation"] != "低/可固定", "parameter"
            ].tolist(),
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        ranking = result.parameter_sensitivity.sort_values("importance")
        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.barh(ranking["parameter"], ranking["importance_percent"], color="#1261a0")
        axis.set_xlabel("Morris importance (%)")
        axis.set_title("Pre-model CST Parameter Screening")
        axis.grid(axis="x", alpha=0.25)
        figure.tight_layout()
        figure.savefig(self.output_dir / "morris_parameter_importance.png", dpi=180)
        plt.close(figure)

    def stop(self) -> None:
        self.stop_event.set()
        self.campaign.request_stop()
