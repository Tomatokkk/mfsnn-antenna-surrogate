"""Campaign orchestration, process control, resume support and data packaging."""

from __future__ import annotations

import json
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
from shared.config import workspace_path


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
        self.progress_callback = progress_callback or (lambda message, current, total: None)
        self.log_callback = log_callback or print
        self.stop_requested = False

    @property
    def cst_python(self) -> Path:
        return Path(self.config["cst"]["install_dir"]) / "AMD64" / "python" / "python.bat"

    @property
    def worker(self) -> Path:
        return Path(__file__).resolve().with_name("cst_worker.py")

    def doctor(self) -> Dict[str, object]:
        checks = {
            "cst_python": str(self.cst_python),
            "cst_python_exists": self.cst_python.exists(),
            "worker": str(self.worker),
            "worker_exists": self.worker.exists(),
            "workspace": str(self.root),
            "workspace_parent_exists": self.root.parent.exists(),
        }
        if not checks["cst_python_exists"]:
            raise FileNotFoundError(f"CST bundled Python not found: {self.cst_python}")
        return checks

    def request_stop(self) -> None:
        self.stop_requested = True

    def prepare(self, overwrite: bool = False) -> pd.DataFrame:
        manifest = build_campaign(self.config, overwrite=overwrite)
        self.log_callback(f"任务清单：{self.root / 'manifest.csv'}（{len(manifest)} 个设计）")
        return manifest

    def _job(self, task: Mapping) -> Dict:
        return {
            "schema_version": 1,
            "task_id": str(task["task_id"]),
            "design_id": str(task["design_id"]),
            "fidelity": str(task["fidelity"]),
            "split": str(task["split"]),
            "design": {"W": float(task["W"]), "L": float(task["L"])},
            "antenna": self.config["antenna"],
            "frequency": self.config["frequency"],
            "mesh": self.config["fidelity"][str(task["fidelity"])],
            "output_dir": str((self.root / "raw" / str(task["task_id"])).resolve()),
        }

    def _run_one(self, task: Mapping, build_only: bool = False) -> Dict:
        output_dir = self.root / "raw" / str(task["task_id"])
        output_dir.mkdir(parents=True, exist_ok=True)
        job_path = output_dir / "job.json"
        with job_path.open("w", encoding="utf-8") as handle:
            json.dump(self._job(task), handle, indent=2, ensure_ascii=False)
        command = [str(self.cst_python), str(self.worker), "--job", str(job_path)]
        if build_only:
            command.append("--build-only")
        self.log_callback(
            f"启动 CST：{task['design_id']} [{str(task['fidelity']).upper()}] "
            f"W={float(task['W']):.3f}, L={float(task['L']):.3f}"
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
        manifest = self.prepare(overwrite=False)
        for column in ("status", "error", "elapsed_seconds"):
            manifest[column] = manifest[column].astype("object")
        total = len(manifest) if limit is None else min(len(manifest), limit)
        attempted = 0
        for index, task in manifest.iterrows():
            if attempted >= total or self.stop_requested:
                break
            result_file = self.root / "raw" / str(task["task_id"]) / "s11.csv"
            status_file = self.root / "raw" / str(task["task_id"]) / "status.json"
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
            manifest.to_csv(self.root / "manifest.csv", index=False)
            self.progress_callback(str(task["design_id"]), attempted, total)
            if manifest.at[index, "status"] == "failed":
                self.log_callback(f"任务失败：{manifest.at[index, 'error']}")
        combine_results(self.config, manifest.to_dict("records"))
        return manifest

    def package(self) -> Path:
        manifest_path = self.root / "manifest.csv"
        if not manifest_path.exists():
            raise FileNotFoundError("No campaign manifest; prepare or run the campaign first")
        package_dir = self.root / "packages"
        package_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        package_path = package_dir / f"{self.config['project']['name']}_{timestamp}.tar.gz"
        with tarfile.open(package_path, "w:gz") as archive:
            for name in ("campaign.json", "config.snapshot.json", "manifest.csv", "datasets"):
                source = self.root / name
                if source.exists():
                    archive.add(source, arcname=name)
            raw_root = self.root / "raw"
            if raw_root.exists():
                for sample_dir in raw_root.iterdir():
                    if not sample_dir.is_dir():
                        continue
                    for filename in ("job.json", "status.json", "s11.csv", "s11.s1p"):
                        source = sample_dir / filename
                        if source.exists():
                            archive.add(source, arcname=f"raw/{sample_dir.name}/{filename}")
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
