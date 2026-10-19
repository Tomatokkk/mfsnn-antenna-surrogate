"""Campaign orchestration, process control, resume support and data packaging."""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Union

import numpy as np
import pandas as pd

from shared.campaign import build_campaign, combine_results, completed_job_status
from shared.config import (
    initialize_workspace,
    parameter_catalog,
    variable_bounds,
    variable_names,
    workspace_path,
)
from .cst_worker import validate_antenna_recipe
from shared.constraints import design_validator


ProgressCallback = Callable[[str, int, int], None]
LogCallback = Callable[[str], None]


def evaluate_fidelity_pair(
    lf_frame: pd.DataFrame,
    hf_frame: pd.DataFrame,
    lf_status: Mapping,
    hf_status: Mapping,
    thresholds: Mapping,
) -> tuple[Dict[str, object], pd.DataFrame]:
    """Compare paired LF/HF curves and return a machine-readable gate report."""
    required = {"frequency", "ReS11", "ImS11"}
    for label, frame in (("LF", lf_frame), ("HF", hf_frame)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} calibration data is missing columns: {sorted(missing)}")
    paired = pd.merge(
        lf_frame[["frequency", "ReS11", "ImS11"]],
        hf_frame[["frequency", "ReS11", "ImS11"]],
        on="frequency",
        how="inner",
        suffixes=("_lf", "_hf"),
    ).sort_values("frequency")
    if len(paired) < 3:
        raise ValueError("LF/HF calibration curves have fewer than 3 matching frequency points")
    paired["AbsS11_lf"] = (paired["ReS11_lf"] ** 2 + paired["ImS11_lf"] ** 2) ** 0.5
    paired["AbsS11_hf"] = (paired["ReS11_hf"] ** 2 + paired["ImS11_hf"] ** 2) ** 0.5
    error_squared = (
        (paired["ReS11_hf"] - paired["ReS11_lf"]) ** 2
        + (paired["ImS11_hf"] - paired["ImS11_lf"]) ** 2
    )
    correlations = {
        "real": float(paired["ReS11_lf"].corr(paired["ReS11_hf"])),
        "imag": float(paired["ImS11_lf"].corr(paired["ImS11_hf"])),
    }

    def ratio(numerator, denominator):
        if numerator is None or denominator in (None, 0):
            return None
        return float(numerator) / float(denominator)

    mesh_ratio = ratio(hf_status.get("mesh_cells"), lf_status.get("mesh_cells"))
    lf_seconds = lf_status.get("solver_seconds", lf_status.get("elapsed_seconds"))
    hf_seconds = hf_status.get("solver_seconds", hf_status.get("elapsed_seconds"))
    time_ratio = ratio(hf_seconds, lf_seconds)
    max_lf = float(paired["AbsS11_lf"].max())
    max_hf = float(paired["AbsS11_hf"].max())
    min_lf_db = float(20.0 * np.log10(max(float(paired["AbsS11_lf"].min()), 1e-12)))
    min_hf_db = float(20.0 * np.log10(max(float(paired["AbsS11_hf"].min()), 1e-12)))
    checks = {
        "mesh_ratio": mesh_ratio is not None
        and mesh_ratio >= float(thresholds["min_mesh_ratio"]),
        "time_ratio": time_ratio is not None
        and time_ratio >= float(thresholds["min_time_ratio"]),
        "curve_correlation": all(
            pd.notna(value) and value >= float(thresholds["min_correlation"])
            for value in correlations.values()
        ),
        "lf_passivity": max_lf <= float(thresholds["max_lf_abs_s11"]),
        "hf_passivity": max_hf <= float(thresholds["max_hf_abs_s11"]),
        # Passivity alone cannot detect an incorrectly defined port: the old
        # Antenna-1 recipe produced a passive but nearly flat 0 dB curve.
        "hf_resonance": min_hf_db <= float(thresholds["max_hf_resonance_db"]),
    }
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "matching_frequency_points": int(len(paired)),
            "lf_mesh_cells": lf_status.get("mesh_cells"),
            "hf_mesh_cells": hf_status.get("mesh_cells"),
            "mesh_ratio_hf_over_lf": mesh_ratio,
            "lf_solver_seconds": lf_seconds,
            "hf_solver_seconds": hf_seconds,
            "time_ratio_hf_over_lf": time_ratio,
            "correlation_real": correlations["real"] if pd.notna(correlations["real"]) else None,
            "correlation_imag": correlations["imag"] if pd.notna(correlations["imag"]) else None,
            "complex_rmse": float(error_squared.mean() ** 0.5),
            "max_abs_s11_lf": max_lf,
            "max_abs_s11_hf": max_hf,
            "min_s11_db_lf": min_lf_db,
            "min_s11_db_hf": min_hf_db,
            "lf_passivity_violations": int((paired["AbsS11_lf"] > 1.0).sum()),
            "hf_passivity_violations": int((paired["AbsS11_hf"] > 1.0).sum()),
        },
        "thresholds": dict(thresholds),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    report["reason"] = (
        "校准通过"
        if not failed_checks
        else "未通过检查项：" + ", ".join(failed_checks)
    )
    return report, paired


class CampaignController:
    def __init__(
        self,
        config: Mapping,
        progress_callback: Optional[ProgressCallback] = None,
        log_callback: Optional[LogCallback] = None,
    ):
        self.config = config
        self.root = workspace_path(config)
        self.layout = initialize_workspace(config)
        self.progress_callback = progress_callback or (lambda message, current, total: None)
        external_log = log_callback or print
        self.session_log = self.layout["logs"] / time.strftime("session_%Y%m%d.log")

        def write_log(message):
            text = str(message)
            with self.session_log.open("a", encoding="utf-8") as handle:
                handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
            external_log(text)

        self.log_callback = write_log
        self.stop_requested = False
        self.recipe_summary = validate_antenna_recipe(self.config["antenna"])

    @property
    def cst_python(self) -> Path:
        return Path(self.config["cst"]["install_dir"]) / "AMD64" / "python" / "python.bat"

    @property
    def worker(self) -> Path:
        return Path(__file__).resolve().with_name("cst_worker.py")

    @property
    def approval_path(self) -> Path:
        return self.layout["configs"] / "model_approval.json"

    @property
    def calibration_path(self) -> Path:
        return self.layout["calibration"] / "fidelity_calibration.json"

    def geometry_fingerprint(self) -> str:
        payload = json.dumps(
            self.config["antenna"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def calibration_fingerprint(self) -> str:
        payload = {
            "antenna": self.config["antenna"],
            "frequency": self.config["frequency"],
            "fidelity": self.config["fidelity"],
            "thresholds": self.config["calibration"],
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _preview_task(self) -> Dict[str, object]:
        design = {}
        catalog = parameter_catalog(self.config)
        for name in variable_names(self.config):
            design[name] = float(catalog[name]["value"])
        fingerprint = self.geometry_fingerprint()
        return {
            "task_id": f"preview_{fingerprint[:16]}",
            "design_id": "preview_model",
            "fidelity": "hf",
            "split": "preview",
            **design,
        }

    def build_preview(self) -> Dict:
        self.doctor()
        task = self._preview_task()
        status = self._run_one(task, build_only=True)
        if status.get("status") != "built":
            raise RuntimeError(status.get("error", "CST preview build failed"))
        return status

    def approve_preview(self) -> Path:
        task = self._preview_task()
        preview_dir = self.layout["cst_jobs"] / str(task["task_id"])
        status_path = preview_dir / "status.json"
        model_path = preview_dir / "model.cst"
        if not status_path.exists() or not model_path.exists():
            raise FileNotFoundError("请先构建预览模型，再确认模型")
        with status_path.open("r", encoding="utf-8") as handle:
            status = json.load(handle)
        if status.get("status") not in {"built", "completed"}:
            raise RuntimeError("预览模型尚未成功构建")
        self.root.mkdir(parents=True, exist_ok=True)
        approval = {
            "schema_version": 1,
            "approved": True,
            "antenna_fingerprint": self.geometry_fingerprint(),
            "approved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "preview_task_id": task["task_id"],
            "model_path": str(model_path.resolve()),
        }
        with self.approval_path.open("w", encoding="utf-8") as handle:
            json.dump(approval, handle, indent=2, ensure_ascii=False)
        self.log_callback(f"模型已确认：{self.approval_path}")
        return self.approval_path

    def approval_status(self) -> Dict[str, object]:
        expected = self.geometry_fingerprint()
        if not self.approval_path.exists():
            return {"approved": False, "reason": "尚未确认预览模型"}
        with self.approval_path.open("r", encoding="utf-8") as handle:
            approval = json.load(handle)
        if approval.get("antenna_fingerprint") != expected:
            return {"approved": False, "reason": "天线参数或几何配置已变化，旧确认已失效"}
        model_value = str(approval.get("model_path", "")).strip()
        if not model_value or not Path(model_value).exists():
            return {"approved": False, "reason": "已确认的 CST 预览模型不存在"}
        return {**approval, "approved": bool(approval.get("approved"))}

    def require_model_approval(self) -> None:
        approval = self.approval_status()
        if not approval.get("approved"):
            raise RuntimeError(
                f"批量仿真已暂停：{approval.get('reason')}。请先构建单个模型并人工确认。"
            )

    def calibration_status(self) -> Dict[str, object]:
        if not self.calibration_path.exists():
            return {"passed": False, "reason": "尚未进行 LF/HF 保真度校准"}
        try:
            with self.calibration_path.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
        except (OSError, ValueError) as error:
            return {"passed": False, "reason": f"校准报告无法读取：{error}"}
        if report.get("calibration_fingerprint") != self.calibration_fingerprint():
            return {"passed": False, "reason": "频段、天线或保真度设置已变化，旧校准已失效"}
        return report

    def require_fidelity_calibration(self) -> None:
        calibration = self.config["calibration"]
        if not calibration.get("require_before_large_batch", True):
            return
        total = sum(int(self.config["sampling"][key]) for key in (
            "lf_designs", "hf_designs", "test_designs"
        ))
        if total <= int(calibration["large_batch_threshold"]):
            return
        status = self.calibration_status()
        if not status.get("passed"):
            raise RuntimeError(
                f"批量仿真已暂停：{status.get('reason', '保真度校准未通过')}。"
                "请先点击“保真度校准”，确认 LF 明显更快/更粗且与 HF 曲线相关。"
            )

    def doctor(self) -> Dict[str, object]:
        checks = {
            "cst_python": str(self.cst_python),
            "cst_python_exists": self.cst_python.exists(),
            "worker": str(self.worker),
            "worker_exists": self.worker.exists(),
            "workspace": str(self.root),
            "workspace_parent_exists": self.root.parent.exists(),
            "antenna_recipe": self.recipe_summary,
            "model_approval": self.approval_status(),
            "fidelity_calibration": self.calibration_status(),
        }
        if not checks["cst_python_exists"]:
            raise FileNotFoundError(f"CST bundled Python not found: {self.cst_python}")
        return checks

    def request_stop(self) -> None:
        self.stop_requested = True

    def prepare(self, overwrite: bool = False) -> pd.DataFrame:
        manifest = build_campaign(self.config, overwrite=overwrite)
        self.log_callback(
            f"任务清单：{self.layout['campaign'] / 'manifest.csv'}（{len(manifest)} 个设计）"
        )
        return manifest

    def _calibration_tasks(self) -> list[Dict[str, object]]:
        catalog = parameter_catalog(self.config)
        reference = self.config["calibration"].get("reference_design", {})
        bounds = variable_bounds(self.config)
        design = {
            name: float(reference.get(name, catalog[name]["value"]))
            for name in variable_names(self.config)
        }
        for name, value in design.items():
            lower, upper = bounds[name]
            if not lower <= value <= upper:
                raise ValueError(
                    f"校准参考结构 {name}={value:g} 超出设计范围 [{lower:g}, {upper:g}]"
                )
        token = self.calibration_fingerprint()[:16]
        return [
            {
                "task_id": f"calibration_{fidelity}_{token}",
                "design_id": "calibration_midpoint",
                "fidelity": fidelity,
                "split": "calibration",
                **design,
            }
            for fidelity in ("lf", "hf")
        ]

    def _reusable_calibration_task(self, task: Mapping):
        """Resolve a prior calibration reference using this fidelity's exact job contract.

        The pair fingerprint changes when either mesh changes. A still-identical HF
        result can therefore have an older token; retain its actual identity rather
        than renaming its files or recalculating it because only LF was refined.
        """
        reports = [self.calibration_path]
        history = self.layout["calibration"] / "history"
        if history.is_dir():
            reports.extend(sorted(history.glob("*/fidelity_calibration.json"), reverse=True))
        fidelity = str(task["fidelity"])
        seen = {str(task["task_id"])}
        for report_path in reports:
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                task_id = str(report[f"{fidelity}_task_id"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if (task_id in seen or Path(task_id).name != task_id
                    or not task_id.startswith(f"calibration_{fidelity}_")):
                continue
            seen.add(task_id)
            candidate = {**task, "task_id": task_id}
            status = completed_job_status(self.config, candidate)
            if status is not None:
                return candidate, status, report_path
        return None

    def _archive_calibration_report(self) -> Optional[Path]:
        """Preserve the old paired curves and report before replacing either file."""
        files = [self.calibration_path, self.layout["calibration"] / "paired_s11.csv"]
        if not any(path.is_file() for path in files):
            return None
        archive = self.layout["calibration"] / "history" / str(time.time_ns())
        archive.mkdir(parents=True, exist_ok=False)
        for path in files:
            if path.is_file():
                shutil.copy2(path, archive / path.name)
        return archive

    def calibrate_fidelity(self, force: bool = False) -> Dict[str, object]:
        """Run the same representative design at LF and HF, then verify separation."""
        self.doctor()
        self.require_model_approval()
        tasks = self._calibration_tasks()
        statuses: Dict[str, Dict] = {}
        sources = {}
        for current, task in enumerate(tasks, start=1):
            fidelity = str(task["fidelity"])
            status = completed_job_status(self.config, task) if not force else None
            prior_report = None
            if status is None and not force:
                reusable = self._reusable_calibration_task(task)
                if reusable is not None:
                    task, status, prior_report = reusable
                    tasks[current - 1] = task
            result_path = self.layout["cst_jobs"] / str(task["task_id"]) / "s11.csv"
            reused = status is not None
            if status is None:
                status = self._run_one(task)
            else:
                self.log_callback(f"复用已有 {fidelity.upper()} 校准结果：{result_path}")
            if status.get("status") != "completed":
                raise RuntimeError(
                    f"{fidelity.upper()} 校准仿真失败：{status.get('error', 'unknown error')}"
                )
            statuses[fidelity] = status
            sources[fidelity] = {
                "task_id": str(task["task_id"]),
                "reused": reused,
                "source_report_path": str(prior_report) if prior_report else None,
            }
            self.progress_callback(f"保真度校准 {fidelity.upper()}", current, 2)
            if self.stop_requested and current < 2:
                raise RuntimeError("保真度校准已安全停止")

        lf_path = self.layout["cst_jobs"] / str(tasks[0]["task_id"]) / "s11.csv"
        hf_path = self.layout["cst_jobs"] / str(tasks[1]["task_id"]) / "s11.csv"
        report, paired = evaluate_fidelity_pair(
            pd.read_csv(lf_path),
            pd.read_csv(hf_path),
            statuses["lf"],
            statuses["hf"],
            self.config["calibration"],
        )
        report.update(
            {
                "schema_version": 1,
                "calibration_fingerprint": self.calibration_fingerprint(),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "design": {
                    name: float(tasks[0][name]) for name in variable_names(self.config)
                },
                "lf_task_id": tasks[0]["task_id"],
                "hf_task_id": tasks[1]["task_id"],
                "task_sources": sources,
            }
        )
        self.layout["calibration"].mkdir(parents=True, exist_ok=True)
        archived = self._archive_calibration_report()
        if archived is not None:
            report["previous_report_archive"] = str(archived)
            for source in sources.values():
                if source["source_report_path"] == str(self.calibration_path):
                    source["source_report_path"] = str(archived / self.calibration_path.name)
        paired.to_csv(self.layout["calibration"] / "paired_s11.csv", index=False)
        with self.calibration_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        metrics = report["metrics"]
        self.log_callback(
            "保真度校准{}：网格比 {:.2f}，耗时比 {:.2f}，Re/Im 相关性 {:.3f}/{:.3f}".format(
                "通过" if report["passed"] else "未通过",
                metrics["mesh_ratio_hf_over_lf"] or 0.0,
                metrics["time_ratio_hf_over_lf"] or 0.0,
                metrics["correlation_real"] or 0.0,
                metrics["correlation_imag"] or 0.0,
            )
        )
        return report

    def validate_prediction(
        self, parameters: Mapping[str, float], force: bool = False
    ) -> Dict[str, object]:
        """Run one reusable HF CST job for a model-predicted design."""
        self.doctor()
        self.require_model_approval()
        expected = variable_names(self.config)
        missing = [name for name in expected if name not in parameters]
        extra = [name for name in parameters if name not in expected]
        if missing or extra:
            raise ValueError(f"CST 验证参数不匹配；缺少={missing}，多余={extra}")
        bounds = variable_bounds(self.config)
        design = {}
        for name in expected:
            value = float(parameters[name])
            lower, upper = bounds[name]
            if not lower <= value <= upper:
                raise ValueError(f"{name}={value:g} 超出当前仿真范围 [{lower:g}, {upper:g}]")
            design[name] = value
        validator = design_validator(self.config)
        if validator is not None and not validator(design):
            raise ValueError("CST 验证设计违反几何约束，禁止生成超出基板或非法结构")
        payload = {
            "antenna": self.config["antenna"],
            "frequency": self.config["frequency"],
            "hf_mesh": self.config["fidelity"]["hf"],
            "design": design,
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        token = hashlib.sha256(encoded).hexdigest()[:16]
        task = {
            "task_id": f"prediction_hf_{token}",
            "design_id": f"prediction_{token[:8]}",
            "fidelity": "hf",
            "split": "prediction_validation",
            **design,
        }
        output_dir = self.layout["cst_jobs"] / str(task["task_id"])
        result_path = output_dir / "s11.csv"
        status = completed_job_status(self.config, task) if not force else None
        if status is not None:
            self.log_callback(f"复用已有 HF 验证结果：{result_path}")
        if status is None:
            status = self._run_one(task)
        if status.get("status") != "completed" or not result_path.exists():
            raise RuntimeError(status.get("error", "HF CST prediction validation failed"))
        return {
            **status,
            "task_id": task["task_id"],
            "design_id": task["design_id"],
            "parameters": design,
            "s11_csv": str(result_path.resolve()),
        }

    def _job(self, task: Mapping) -> Dict:
        design = {name: float(task[name]) for name in variable_names(self.config)}
        validator = design_validator(self.config)
        if validator is not None and not validator(design):
            raise ValueError(f"任务 {task.get('design_id')} 违反天线几何约束")
        return {
            "schema_version": 2,
            "task_id": str(task["task_id"]),
            "design_id": str(task["design_id"]),
            "fidelity": str(task["fidelity"]),
            "split": str(task["split"]),
            "design": design,
            "antenna": self.config["antenna"],
            "frequency": self.config["frequency"],
            "mesh": self.config["fidelity"][str(task["fidelity"])],
            "output_dir": str((self.layout["cst_jobs"] / str(task["task_id"])).resolve()),
        }

    def _archive_previous_attempt(self, output_dir: Path) -> Optional[Path]:
        """Preserve a failed/forced prior attempt before writing the same task."""
        output_dir = Path(output_dir).resolve()
        jobs_root = self.layout['cst_jobs'].resolve()
        if output_dir.parent != jobs_root:
            raise ValueError('CST task directory must be a direct child of this workspace jobs directory')
        if not output_dir.exists() or not any(output_dir.iterdir()):
            return None
        archive = jobs_root.parent/'attempts'/output_dir.name/str(time.time_ns())
        if jobs_root.parent not in archive.resolve().parents:
            raise ValueError('CST attempt archive must remain within this workspace')
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(output_dir), str(archive))
        self.log_callback(f'保留上一次计算：{archive}')
        return archive

    def _run_one(self, task: Mapping, build_only: bool = False) -> Dict:
        output_dir = self.layout["cst_jobs"] / str(task["task_id"])
        self._archive_previous_attempt(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        job_path = output_dir / "job.json"
        with job_path.open("w", encoding="utf-8") as handle:
            json.dump(self._job(task), handle, indent=2, ensure_ascii=False)
        command = [str(self.cst_python), str(self.worker), "--job", str(job_path)]
        if build_only:
            command.append("--build-only")
        values = ", ".join(
            f"{name}={float(task[name]):.3f}" for name in variable_names(self.config)
        )
        self.log_callback(
            f"启动 CST：{task['design_id']} [{str(task['fidelity']).upper()}] {values}"
        )
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        process = subprocess.Popen(
            command,
            cwd=str(Path(__file__).resolve().parent.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        while process.poll() is None:
            if self.stop_requested:
                self.log_callback("已请求安全停止；当前样本完成后不再启动下一项。")
            line = process.stdout.readline() if process.stdout else ""
            if line.strip():
                self.log_callback(line.rstrip())
        if process.stdout:
            remainder = process.stdout.read()
            if remainder.strip():
                self.log_callback(remainder.rstrip())
        status_path = output_dir / "status.json"
        if status_path.exists():
            with status_path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        return {"status": "failed", "error": f"CST worker exited with code {process.returncode}"}

    def run_task_manifest(
        self,
        manifest: pd.DataFrame,
        manifest_path: Path,
        resume: bool = True,
        require_calibration: bool = False,
    ) -> pd.DataFrame:
        """Run a caller-owned CST manifest without polluting training datasets.

        This is used by pre-model sensitivity screening.  The same model
        approval, CST worker, job schema, resume logic and LF/HF settings are
        reused, while the formal LHS campaign remains untouched.
        """

        self.doctor()
        self.require_model_approval()
        if require_calibration:
            self.require_fidelity_calibration()
        manifest = manifest.copy()
        for column in ("status", "error", "elapsed_seconds"):
            if column not in manifest:
                manifest[column] = ""
            manifest[column] = manifest[column].astype("object")
        manifest_path = Path(manifest_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        total = len(manifest)
        for attempted, (index, task) in enumerate(manifest.iterrows(), start=1):
            if self.stop_requested:
                break
            reusable = completed_job_status(self.config, task) is not None
            if resume and reusable:
                manifest.at[index, "status"] = "completed"
                self.log_callback(f"跳过已完成筛选任务：{task['design_id']}")
            else:
                status = self._run_one(task)
                manifest.at[index, "status"] = status.get("status", "failed")
                manifest.at[index, "error"] = status.get("error", "")
                manifest.at[index, "elapsed_seconds"] = status.get("elapsed_seconds", "")
            manifest.to_csv(manifest_path, index=False)
            self.progress_callback(str(task["design_id"]), attempted, total)
            if manifest.at[index, "status"] == "failed":
                self.log_callback(f"筛选任务失败：{manifest.at[index, 'error']}")
        return manifest

    def run(self, resume: bool = True, limit: Optional[int] = None, build_only: bool = False) -> pd.DataFrame:
        self.doctor()
        if not build_only:
            self.require_model_approval()
            self.require_fidelity_calibration()
        manifest = self.prepare(overwrite=False)
        for column in ("status", "error", "elapsed_seconds"):
            manifest[column] = manifest[column].astype("object")
        total = len(manifest) if limit is None else min(len(manifest), limit)
        attempted = 0
        for index, task in manifest.iterrows():
            if attempted >= total or self.stop_requested:
                break
            previous = completed_job_status(self.config, task, build_only=build_only) if resume else None
            if previous is not None:
                manifest.at[index, "status"] = previous["status"]
                manifest.at[index, "error"] = ""
                manifest.at[index, "elapsed_seconds"] = previous.get("elapsed_seconds", "")
                self.log_callback(f"跳过已完成任务：{task['design_id']}")
            else:
                status = self._run_one(task, build_only=build_only)
                manifest.at[index, "status"] = status.get("status", "failed")
                manifest.at[index, "error"] = status.get("error", "")
                manifest.at[index, "elapsed_seconds"] = status.get("elapsed_seconds", "")
            attempted += 1
            manifest.to_csv(self.layout["campaign"] / "manifest.csv", index=False)
            self.progress_callback(str(task["design_id"]), attempted, total)
            if manifest.at[index, "status"] == "failed":
                self.log_callback(f"任务失败：{manifest.at[index, 'error']}")
        if not build_only:
            combine_results(self.config, manifest.to_dict("records"))
        return manifest

    def package(self) -> Path:
        manifest_path = self.layout["campaign"] / "manifest.csv"
        if not manifest_path.exists():
            raise FileNotFoundError("No campaign manifest; prepare or run the campaign first")
        package_dir = self.layout["packages"]
        package_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        package_path = package_dir / f"{self.config['project']['name']}_{timestamp}.tar.gz"
        with tarfile.open(package_path, "w:gz") as archive:
            archive.add(self.layout["campaign"], arcname="data/campaign")
            if self.layout["datasets"].exists():
                archive.add(self.layout["datasets"], arcname="data/datasets")
            if self.layout["calibration"].exists():
                archive.add(self.layout["calibration"], arcname="data/calibration")
            if self.layout["configs"].exists():
                archive.add(self.layout["configs"], arcname="configs")
            raw_root = self.layout["cst_jobs"]
            if raw_root.exists():
                for sample_dir in raw_root.iterdir():
                    if not sample_dir.is_dir():
                        continue
                    for filename in ("job.json", "status.json", "s11.csv", "s11.s1p"):
                        source = sample_dir / filename
                        if source.exists():
                            archive.add(source, arcname=f"cst/jobs/{sample_dir.name}/{filename}")
        checksum = self._sha256(package_path)
        with package_path.with_suffix(package_path.suffix + ".sha256").open("w", encoding="utf-8") as handle:
            handle.write(f"{checksum}  {package_path.name}\n")
        self.log_callback(f"数据包已生成：{package_path}")
        return package_path

    def transfer(self, package_path: Optional[Path] = None) -> Union[Path, str]:
        package_path = package_path or self.package()
        transfer = self.config["transfer"]
        mode = transfer["mode"]
        if mode == "none":
            return package_path
        if mode == "shared_folder":
            target_dir = Path(transfer["shared_directory"])
            target_dir.mkdir(parents=True, exist_ok=True)
            partial = target_dir / (package_path.name + ".partial")
            final = target_dir / package_path.name
            shutil.copy2(package_path, partial)
            os.replace(partial, final)
            shutil.copy2(package_path.with_suffix(package_path.suffix + ".sha256"), target_dir)
            self.log_callback(f"数据包已复制到共享目录：{final}")
            return final
        scp = transfer["scp"]
        if not scp["host"] or not scp["username"]:
            raise ValueError("SCP mode requires host and username")
        command = ["scp", "-P", str(scp.get("port", 22))]
        identity = str(scp.get("identity_file", "")).strip()
        if identity:
            command.extend(["-i", identity])
        destination = f"{scp['username']}@{scp['host']}:{scp['remote_directory'].rstrip('/')}/"
        checksum_path = package_path.with_suffix(package_path.suffix + ".sha256")
        command.extend([str(package_path), str(checksum_path), destination])
        subprocess.run(command, check=True)
        self.log_callback(f"数据包已上传：{destination}{package_path.name}")
        return destination + package_path.name

    @staticmethod
    def _sha256(path: Path) -> str:
        import hashlib

        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
