"""Two paper stages coordinated through the existing CST campaign runner."""

from dataclasses import asdict, dataclass
from pathlib import Path
import copy
import hashlib
import json
import time
import threading

import numpy as np
import pandas as pd

from shared.affine_domain import AffineDomain
from shared.config import initialize_workspace
from shared.constraints import design_validator
from shared.campaign import completed_job_status
from shared.em_validation import band_curve
from windows_cst_runner.controller import CampaignController
from optimization.candidate import build_s11_response
from .cst_screening import build_screening_config
from .domain_discovery import generate_exploration_design
from .fgsa import analyze_fgsa
from .performance_domain import confine_domain
from .morris import MorrisSettings


@dataclass(frozen=True)
class PaperDomainSettings:
    fgsa_samples: int = 50
    prescreen_samples: int = 50
    threshold: float = .9
    fidelity: str = "hf"
    scaling: str = "bounds"
    response_mode: str = "s11_db"
    start_ghz: float = 3.1
    stop_ghz: float = 10.6
    response_points: int = 101
    target_s11_db: float = -10.
    quality_selection: str = "threshold"
    quality_fraction: float = .3
    pca_padding: float = 0.
    seed: int = 42

    def validate(self, bounds):
        if not bounds or not all(len(v) == 2 and np.isfinite(v).all() and v[0] < v[1] for v in bounds.values()):
            raise ValueError("请为所有候选参数设置有限有效范围")
        if not max(3, len(bounds)+1) <= self.fgsa_samples <= 2000 or not 2 <= self.prescreen_samples <= 2000:
            raise ValueError("FGSA样本至少max(3,参数数+1)，预筛选至少2；单阶段上限2000")
        if not np.isfinite([self.threshold, self.start_ghz, self.stop_ghz, self.target_s11_db,
                            self.quality_fraction, self.pca_padding]).all():
            raise ValueError("分析设置必须是有限数值")
        if not 0 < self.threshold <= 1 or not 0 < self.start_ghz < self.stop_ghz or self.response_points < 3:
            raise ValueError("谱阈值、频带或响应频点设置无效")
        if self.fidelity not in ("lf", "hf") or self.scaling not in ("bounds", "physical") or self.response_mode not in ("s11_db", "complex_s11"):
            raise ValueError("Unsupported FGSA fidelity/scaling/response mode")
        if self.quality_selection not in ("threshold", "top_fraction") or not 0 < self.quality_fraction <= 1 or self.pca_padding < 0:
            raise ValueError("优良样本筛选设置无效")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


class PaperDomainController:
    def __init__(self, config, bounds, baseline, settings, event_callback=None, protected_designs=None):
        settings.validate(bounds)
        if 'port_air_margin_factor' in bounds:
            raise ValueError('port_air_margin_factor属于端口数值设置，请校准后固定，不纳入实体FGSA设计变量')
        self.bounds = {name: tuple(map(float, limits)) for name, limits in bounds.items()}
        self.names = list(bounds)
        self.baseline = dict(baseline)
        self.settings = settings
        self.stop_event = threading.Event()
        self.callback = event_callback or (lambda *_: None)
        source = copy.deepcopy(config)
        # The precursor explores the declared initial domain, not an old model's
        # plane. Never silently inherit a previous model-domain constraint.
        source.pop("model_domain", None)
        objective = MorrisSettings(start_ghz=settings.start_ghz, stop_ghz=settings.stop_ghz,
                                   target_s11_db=settings.target_s11_db,
                                   target_frequency_ghz=(settings.start_ghz+settings.stop_ghz)/2)
        self.config = build_screening_config(source, self.bounds, baseline, objective)
        self.layout = initialize_workspace(self.config)
        self.validator = design_validator(self.config)
        self.external_anchors = []
        for supplied in protected_designs or []:
            if set(supplied) != set(self.names):
                raise ValueError("受保护设计必须包含全部实体设计变量，不能只复制少数参数")
            point = {name: float(supplied[name]) for name in self.names}
            if not all(np.isfinite(point[name]) and low <= point[name] <= high
                       for name, (low, high) in self.bounds.items()) or (self.validator and not self.validator(point)):
                raise ValueError("受保护设计超出当前物理范围或违反几何约束")
            if point not in self.external_anchors:
                self.external_anchors.append(point)
        if len(self.external_anchors) >= settings.fgsa_samples:
            raise ValueError("受保护设计数量必须小于FGSA样本预算")
        anchor_identity = {"external_protected_designs": self.external_anchors} if self.external_anchors else {}
        self.identity = _digest({"algorithm": "nearest_fgsa_pca_v2_protected", "settings": asdict(settings),
                                 **anchor_identity,
                                 "bounds": self.bounds, "baseline": baseline,
                                 "antenna": self.config["antenna"], "frequency": self.config["frequency"],
                                 "mesh": self.config["fidelity"][settings.fidelity]})
        root = self.layout["sensitivity"]
        self.fgsa_data_id = _digest({"algorithm": "nearest_fgsa_data_v1", "samples": settings.fgsa_samples,
            **anchor_identity,
            "seed": settings.seed, "fidelity": settings.fidelity, "bounds": self.bounds,
            "antenna": self.config["antenna"], "frequency": self.config["frequency"],
            "mesh": self.config["fidelity"][settings.fidelity]})
        self.fgsa_data_dir = root / f"fgsa_data_{self.fgsa_data_id[:16]}"
        self.fgsa_data_dir.mkdir(exist_ok=True)
        pointer = root / "active_paper_domain.json"
        path = None
        if pointer.exists():
            try:
                value = json.loads(pointer.read_text(encoding="utf-8"))
                candidate = Path(value["output_dir"]).resolve()
                if value["fingerprint"] == self.identity and candidate.parent == root.resolve() and candidate.is_dir():
                    path = candidate
            except (KeyError, OSError, ValueError):
                pass
        if path is None:
            prefix = root / f"paper_{time.strftime('%Y%m%d_%H%M%S')}"
            path, suffix = prefix, 0
            while path.exists():
                suffix += 1
                path = root / f"{prefix.name}_{suffix}"
            path.mkdir()
            pointer.write_text(json.dumps({"fingerprint": self.identity, "output_dir": str(path)}, indent=2), encoding="utf-8")
        self.output_dir = path
        self.fgsa = None
        self.protected_observations = None
        self.result = None
        self.campaign = CampaignController(self.config, progress_callback=lambda message, current, total: self.callback(
            "progress", {"message": message, "current": current, "total": total}), log_callback=self.log)
        (path / "config.json").write_text(json.dumps({"schema_version": 1, "algorithm": "nearest_fgsa_pca_v2_protected",
            "fingerprint": self.identity, "settings": asdict(settings), "bounds": self.bounds,
            "baseline": baseline, "antenna": self.config["antenna"], "frequency": self.config["frequency"],
            **anchor_identity,
            "mesh": self.config["fidelity"][settings.fidelity]}, indent=2), encoding="utf-8")

    def log(self, message):
        text = f"[{time.strftime('%H:%M:%S')}] {message}"
        with (self.output_dir / "paper_domain.log").open("a", encoding="utf-8") as handle:
            handle.write(text+"\n")
        self.callback("log", text)

    def _manifest_path(self, phase):
        if phase == "fgsa":
            return self.fgsa_data_dir / "fgsa_manifest.csv"
        return self.output_dir / f"{phase}_manifest.csv"

    def _tasks(self, physical, phase):
        records = []
        for i, row in enumerate(physical):
            values = dict(zip(self.names, map(float, row)))
            records.append({"design_id": f"{phase}_{i:04d}", "task_id": _digest(
                {"precursor": self.fgsa_data_id if phase == "fgsa" else self.identity,
                 "phase": phase, "design": values})[:16],
                "fidelity": self.settings.fidelity, "split": "paper_precursor", **values,
                "status": "pending", "error": "", "elapsed_seconds": ""})
        return pd.DataFrame(records)

    def prepare_fgsa(self):
        path = self._manifest_path("fgsa")
        if path.exists():
            manifest = pd.read_csv(path)
        else:
            points = generate_exploration_design(self.bounds, self.settings.fgsa_samples, self.settings.seed, self.validator)
            for index, point in enumerate(self.external_anchors):
                points.loc[index, self.names] = [point[name] for name in self.names]
            if points[self.names].duplicated().any():
                raise ValueError("FGSA初始设计重复，请更换种子；不重复计算或投影受保护设计")
            manifest = self._tasks(points[self.names].to_numpy(), "fgsa")
            manifest.to_csv(path, index=False)
        self.callback("prepared", {"phase": "fgsa", "count": len(manifest), "output_dir": str(self.output_dir)})
        manifest.to_csv(self.output_dir / "fgsa_manifest.csv", index=False)
        return manifest

    def build_preview(self):
        self.prepare_fgsa()
        result = self.campaign.build_preview()
        self.callback("preview_built", result)
        return result

    def approve_preview(self):
        path = self.campaign.approve_preview()
        self.callback("preview_approved", str(path))
        return path

    def _load(self, phase, expected):
        manifest = pd.read_csv(self._manifest_path(phase))
        if len(manifest) != expected:
            raise ValueError("任务数与配置不匹配，不允许混用旧前置数据")
        features, scores = [], []
        frequency = np.linspace(self.settings.start_ghz, self.settings.stop_ghz, self.settings.response_points)
        for task in manifest.to_dict("records"):
            path = self.layout["cst_jobs"] / str(task["task_id"]) / "s11.csv"
            if not path.exists():
                raise FileNotFoundError(f"{phase} 数据未完成：{task['design_id']}，请继续仿真")
            if completed_job_status(self.config, task) is None:
                raise ValueError("CST任务完成状态或物理/网格版本不匹配，不能用残留曲线分析，请续跑或检查日志")
            frame = pd.read_csv(path).sort_values("frequency")
            f = frame.frequency.to_numpy(float)
            re, im = frame.ReS11.to_numpy(float), frame.ImS11.to_numpy(float)
            if len(f) < 3 or not np.isfinite(np.r_[f, re, im]).all() or np.any(np.diff(f) <= 0):
                raise ValueError(f"Invalid CST response: {path}")
            if f[0] > frequency[0]+1e-8 or f[-1] < frequency[-1]-1e-8:
                raise ValueError("CST响应没有覆盖指定频带")
            max_abs = self.config["calibration"].get(f"max_{self.settings.fidelity}_abs_s11", 1.06)
            if np.hypot(re, im).max() > max_abs:
                raise ValueError("CST S11严重违反被动性，不能用于敏感方向分析")
            response = build_s11_response(frequency, np.interp(frequency, f, re), np.interp(frequency, f, im))
            features.append(response["s11_db"] if self.settings.response_mode == "s11_db" else
                            np.r_[response["re_s11"], response["im_s11"]])
            # FGSA features may be resampled, but quality screening must retain
            # every original HF peak and both optimization band endpoints.
            _, native_band = band_curve(f, re+1j*im,
                                        (self.settings.start_ghz, self.settings.stop_ghz))
            scores.append(float(20*np.log10(np.maximum(np.abs(native_band), 1e-15)).max()))
        return manifest, np.asarray(features), np.asarray(scores)

    def analyze_fgsa(self):
        manifest, features, scores = self._load("fgsa", self.settings.fgsa_samples)
        self.fgsa = analyze_fgsa(manifest[self.names].to_numpy(float), features, self.bounds,
                                 self.settings.threshold, self.settings.scaling)
        protect = scores <= self.settings.target_s11_db
        # Keep two observed leaders even when an aspirational target has no
        # feasible sample. Protection never relabels them as target-feasible.
        protect[np.argsort(scores, kind="stable")[:2]] = True
        protect[:len(self.external_anchors)] = True
        self.protected_observations = manifest.loc[protect, ["design_id", "task_id", *self.names]].copy()
        self.protected_observations["objective"] = scores[protect]
        self.protected_observations["target_passed"] = scores[protect] <= self.settings.target_s11_db
        self.protected_observations.to_csv(self.output_dir / "protected_observations.csv", index=False)
        self.fgsa.spectrum.to_csv(self.output_dir / "fgsa_spectrum.csv", index=False)
        self.fgsa.loadings.to_csv(self.output_dir / "fgsa_loadings.csv")
        pd.DataFrame(features).to_csv(self.output_dir / "fgsa_response_vectors.csv", index=False)
        summary = {"original_dimensions": len(self.names), "retained_dimensions": self.fgsa.retained,
                   "informative": self.fgsa.informative, "threshold": self.settings.threshold,
                   "eigenvalues": self.fgsa.eigenvalues.tolist(), "basis": self.fgsa.basis.tolist(),
                   "global_optimum_guaranteed": False}
        (self.output_dir / "fgsa_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.log(f"FGSA完成：{len(self.names)} → {self.fgsa.retained} 个联合方向，Cmin={self.settings.threshold}")
        if not self.fgsa.informative:
            self.log("响应几乎不变：未任意删除维度，请先检查仿真/频带是否正常")
        self.callback("fgsa_completed", self.fgsa)
        return self.fgsa

    def run_fgsa(self):
        manifest = self.prepare_fgsa()
        self.campaign.run_task_manifest(manifest, self._manifest_path("fgsa"), resume=True)
        if self.campaign.stop_requested:
            raise InterruptedError("FGSA已安全停止，可续跑")
        return self.analyze_fgsa()

    def prepare_prescreen(self):
        if self.fgsa is None:
            self.analyze_fgsa()
        path = self._manifest_path("prescreen")
        if path.exists():
            manifest = pd.read_csv(path)
            self.reduced = AffineDomain.from_dict(json.loads((self.output_dir / "reduced_domain.json").read_text()))
        else:
            last_error = None
            for dimensions in range(self.fgsa.retained, len(self.names)+1):
                reduced = self.fgsa.space(dimensions, self.protected_observations[self.names].to_numpy(float))
                try:
                    physical, latent = reduced.sample(self.settings.prescreen_samples, self.settings.seed+1009,
                                                      self.validator, self.stop_event)
                    break
                except ValueError as error:
                    last_error = error
            else:
                raise ValueError(f"无法建立几何可行的降维域：{last_error}")
            self.reduced = reduced
            actual_dimensions = reduced.dimensions
            if dimensions != self.fgsa.retained:
                self.log(f"几何可行性保护：保留维度从{self.fgsa.retained}增加为{dimensions}，未强行接受非法平面")
            if actual_dimensions != dimensions:
                self.log(f"已观测优良点保护：增加{actual_dimensions-dimensions}个残差方向，保留全部达标点及当前最好的两个观测点")
            protection_report = {"fgsa_dimensions": self.fgsa.retained,
                "geometry_fallback": dimensions != self.fgsa.retained,
                "geometry_candidate_dimensions": dimensions, "actual_dimensions": actual_dimensions,
                "protected_observation_count": len(self.protected_observations),
                "protected_observations_retained": True}
            (self.output_dir / "reduction_protection.json").write_text(json.dumps(protection_report, indent=2), encoding="utf-8")
            manifest = self._tasks(physical, "prescreen")
            manifest.to_csv(path, index=False)
            pd.DataFrame(latent, columns=[f"z{i+1}" for i in range(actual_dimensions)]).to_csv(self.output_dir / "prescreen_latent.csv", index=False)
            (self.output_dir / "reduced_domain.json").write_text(json.dumps(reduced.to_dict(), indent=2), encoding="utf-8")
        self.callback("prepared", {"phase": "prescreen", "count": len(manifest), "output_dir": str(self.output_dir)})
        return manifest

    def run_prescreen(self):
        manifest = self.prepare_prescreen()
        self.campaign.run_task_manifest(manifest, self._manifest_path("prescreen"), resume=True)
        if self.campaign.stop_requested:
            raise InterruptedError("性能预筛选已安全停止，可续跑")
        return self.analyze_prescreen()

    def analyze_prescreen(self):
        self.prepare_prescreen()
        manifest, _, scores = self._load("prescreen", self.settings.prescreen_samples)
        protected = self.protected_observations
        physical = np.vstack((manifest[self.names].to_numpy(float), protected[self.names].to_numpy(float)))
        all_scores = np.r_[scores, protected.objective.to_numpy(float)]
        mask = np.r_[np.zeros(len(manifest), dtype=bool), np.ones(len(protected), dtype=bool)]
        self.result = confine_domain(self.reduced, physical, all_scores,
                                      self.settings.target_s11_db, self.settings.quality_selection,
                                      self.settings.quality_fraction, self.settings.pca_padding, protected=mask)
        self.result.samples["source_phase"] = ["prescreen"]*len(manifest)+["fgsa"]*len(protected)
        self.result.samples["task_id"] = [*manifest.task_id, *protected.task_id]
        self.result.samples["design_id"] = [*manifest.design_id, *protected.design_id]
        if not self.result.space.contains(protected[self.names].to_numpy(float)).all():
            raise RuntimeError("Final PCA domain lost a protected FGSA observation")
        self.result.space.context = {key: copy.deepcopy(self.config["antenna"].get(key))
                                     for key in ("name", "physics_revision", "geometry", "fixed")}
        self.result.report.update(fingerprint=self.identity, fidelity=self.settings.fidelity,
                                  domain_id=self.result.space.to_dict()["domain_id"],
                                  source_directory=str(self.output_dir), lf_requires_hf_confirmation=self.settings.fidelity == "lf")
        self.result.report.update(fgsa_estimated_dimensions=self.fgsa.retained,
                                  actual_dimensions=self.reduced.dimensions,
                                  dimension_expanded=self.reduced.dimensions != self.fgsa.retained,
                                  geometry_fallback=json.loads((self.output_dir / "reduction_protection.json").read_text())["geometry_fallback"],
                                  protected_fgsa_count=len(protected), protected_observations_retained=True,
                                  mesh_convergence_certified=False)
        self.result.samples.to_csv(self.output_dir / "quality_samples.csv", index=False)
        pd.DataFrame(self.result.pca_basis).to_csv(self.output_dir / "pca_basis.csv", index=False)
        (self.output_dir / "model_domain.json").write_text(json.dumps(self.result.space.to_dict(), indent=2), encoding="utf-8")
        (self.output_dir / "domain_report.json").write_text(json.dumps(self.result.report, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log(self.result.report["status"])
        self.callback("domain_completed", self.result)
        return self.result

    def stop(self):
        self.stop_event.set()
        self.campaign.request_stop()
