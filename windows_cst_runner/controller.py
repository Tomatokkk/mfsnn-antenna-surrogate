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

import pandas as pd

from shared.campaign import build_campaign, combine_results
from shared.config import initialize_workspace, parameter_catalog, variable_names, workspace_path
from .cst_worker import validate_antenna_recipe


ProgressCallback = Callable[[str, int, int], None]
LogCallback = Callable[[str], None]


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

    def geometry_fingerprint(self) -> str:
        payload = json.dumps(
            self.config["antenna"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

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

    def _job(self, task: Mapping) -> Dict:
        design = {name: float(task[name]) for name in variable_names(self.config)}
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

    def _run_one(self, task: Mapping, build_only: bool = False) -> Dict:
        output_dir = self.layout["cst_jobs"] / str(task["task_id"])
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
        process = subprocess.Popen(
            command,
            cwd=str(Path(__file__).resolve().parent.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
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

    def run(self, resume: bool = True, limit: Optional[int] = None, build_only: bool = False) -> pd.DataFrame:
        self.doctor()
        if not build_only:
            self.require_model_approval()
        manifest = self.prepare(overwrite=False)
        for column in ("status", "error", "elapsed_seconds"):
            manifest[column] = manifest[column].astype("object")
        total = len(manifest) if limit is None else min(len(manifest), limit)
        attempted = 0
        for index, task in manifest.iterrows():
            if attempted >= total or self.stop_requested:
                break
            result_file = self.layout["cst_jobs"] / str(task["task_id"]) / "s11.csv"
            status_file = self.layout["cst_jobs"] / str(task["task_id"]) / "status.json"
            if resume and result_file.exists() and not build_only:
                manifest.at[index, "status"] = "completed"
                self.log_callback(f"跳过已完成任务：{task['design_id']}")
            elif resume and build_only and status_file.exists():
                with status_file.open("r", encoding="utf-8") as handle:
                    previous = json.load(handle)
                if previous.get("status") in {"built", "completed"}:
                    manifest.at[index, "status"] = previous["status"]
                    continue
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
