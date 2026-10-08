"""CST orchestration for adaptive pre-model design-domain discovery."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from optimization.candidate import build_s11_response
from shared.config import PAPER_ANTENNA1_NAME, initialize_workspace
from shared.constraints import design_validator
from windows_cst_runner.controller import CampaignController

from .cst_screening import (
    PAPER_ANTENNA1_SCREENING_CONSTRAINTS,
    _evaluate_constraint,
    build_screening_config,
)
from .domain_discovery import (
    DomainDiscoveryResult,
    DomainDiscoverySettings,
    discover_parameter_domain,
    generate_exploration_design,
)
from .morris import MorrisResult, MorrisSettings, evaluate_response_metric
from .range_search import finalize_range_evidence
from .engineering_domain import EngineeringDomain, s11_power_floor_assessment


EventCallback = Callable[[str, object], None]


def _fingerprint(payload: Mapping) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CSTDomainDiscoveryController:
    """Run LF exploration, adversarial infill, and paired HF verification.

    All samples live below ``results/sensitivity/domain_*`` and never pollute
    the formal LF/HF datasets used to train MFSNN.
    """

    def __init__(
        self,
        config: Mapping,
        parameter_bounds: Mapping[str, Sequence[float]],
        baseline_parameters: Mapping[str, float],
        objective_settings: MorrisSettings,
        discovery_settings: DomainDiscoverySettings,
        morris_result: Optional[MorrisResult] = None,
        event_callback: Optional[EventCallback] = None,
    ):
        self.original_config = config
        self.baseline_parameters = {
            name: float(value) for name, value in baseline_parameters.items()
        }
        self.engineering_domain = EngineeringDomain.from_config(parameter_bounds, config).apply_cpw_envelope(config, self.baseline_parameters)
        self.parameter_bounds = dict(self.engineering_domain.hard_bounds)
        objective_settings.validate(self.parameter_bounds)
        discovery_settings.validate(self.parameter_bounds)
        self.objective_settings = objective_settings
        self.discovery_settings = discovery_settings
        self.morris_result = morris_result if self.parameter_bounds == self.engineering_domain.initial_bounds else None
        self.morris_prior_same_domain = self.parameter_bounds == self.engineering_domain.initial_bounds
        self.event_callback = event_callback or (lambda _event, _payload: None)
        self.config = build_screening_config(
            config, self.parameter_bounds, self.baseline_parameters, objective_settings
        )
        self.layout = initialize_workspace(self.config)
        self.identity = _fingerprint(
            {
                "range_algorithm_version": 3,
                "engineering_domain": self.engineering_domain.to_dict(),
                "antenna": self.config["antenna"],
                "frequency": self.config["frequency"],
                "bounds": self.parameter_bounds,
                "objective": objective_settings.to_dict(),
                "discovery": discovery_settings.to_dict(),
                "morris_prior": (
                    self.morris_result.parameter_sensitivity.to_dict("records") if self.morris_result is not None else None
                ),
                "lf_mesh": self.config.get("fidelity", {}).get("lf"),
                "hf_mesh": self.config.get("fidelity", {}).get("hf"),
            }
        )
        self.output_dir = self._resolve_output_dir()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.output_dir / "domain_manifest.csv"
        self.log_path = self.output_dir / "domain_discovery_log.txt"
        self.result: Optional[DomainDiscoveryResult] = None
        self.geometry_validator = self._validator()
        self.campaign = CampaignController(
            self.config,
            progress_callback=lambda message, current, total: self._emit(
                "domain_progress",
                {"message": message, "current": current, "total": total},
            ),
            log_callback=self.log,
        )

    def _resolve_output_dir(self) -> Path:
        root = self.layout["sensitivity"]
        pointer = root / "active_domain_discovery.json"
        if pointer.exists():
            try:
                payload = json.loads(pointer.read_text(encoding="utf-8"))
                path = Path(payload["output_dir"])
                if payload.get("fingerprint") == self.identity and path.is_dir():
                    return path
            except (OSError, ValueError, KeyError):
                pass
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = root / f"domain_{timestamp}"
        suffix = 1
        while path.exists():
            path = root / f"domain_{timestamp}_{suffix:02d}"
            suffix += 1
        pointer.write_text(
            json.dumps(
                {"fingerprint": self.identity, "output_dir": str(path)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return path

    def _emit(self, event: str, payload) -> None:
        self.event_callback(event, payload)

    def log(self, message: str) -> None:
        text = f"[{time.strftime('%H:%M:%S')}] {message}"
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
        self._emit("domain_log", text)

    def _validator(self):
        return design_validator(self.config)

    def _task_rows(
        self,
        designs: pd.DataFrame,
        fidelity: str,
        phase: str,
        round_index: int,
    ) -> list[dict]:
        rows = []
        names = list(self.parameter_bounds)
        for sequence, source in designs.iterrows():
            values = {name: float(source[name]) for name in names}
            design_id = str(source.get("design_id") or f"domain_{phase}_{round_index}_{sequence:04d}")
            task_id = _fingerprint(
                {"domain": self.identity, "fidelity": fidelity, "phase": phase, **values}
            )[:16]
            rows.append(
                {
                    "design_id": design_id,
                    "task_id": task_id,
                    "fidelity": fidelity,
                    "split": "domain_discovery",
                    "domain_phase": phase,
                    "domain_round": int(round_index),
                    "domain_purpose": str(source.get("purpose", phase)),
                    **values,
                    "status": "pending",
                    "error": "",
                    "elapsed_seconds": "",
                }
            )
        return rows

    def prepare(self, overwrite: bool = False) -> pd.DataFrame:
        if self.manifest_path.exists() and not overwrite:
            manifest = pd.read_csv(self.manifest_path)
            self._emit("domain_prepared", {"manifest": manifest, "output_dir": self.output_dir})
            return manifest
        design = generate_exploration_design(
            self.parameter_bounds,
            int(self.discovery_settings.initial_samples),
            int(self.discovery_settings.random_seed),
            validator=self.geometry_validator,
        )
        manifest = pd.DataFrame(self._task_rows(design, "lf", "exploration", 0))
        manifest.to_csv(self.manifest_path, index=False)
        payload = {
            "schema_version": 2,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "fingerprint": self.identity,
            "range_algorithm_version": 3,
            "engineering_domain": self.engineering_domain.to_dict(),
            "morris_prior_same_domain": self.morris_prior_same_domain,
            "antenna": self.config["antenna"],
            "frequency": self.config["frequency"],
            "fidelity": self.config["fidelity"],
            "morris_prior": (self.morris_result.parameter_sensitivity.to_dict("records")
                             if self.morris_result is not None else None),
            "parameter_bounds": self.parameter_bounds,
            "baseline_parameters": self.baseline_parameters,
            "objective": self.objective_settings.to_dict(),
            "domain_discovery": self.discovery_settings.to_dict(),
            "mathematical_scope": (
                "Bootstrap RBF uncertainty + DGSM + conservative LCB potential set + "
                "outside-domain falsification; empirical evidence, not calibrated coverage. "
                "Optional HF Lipschitz box bounds are conditional on valid global K and error bound."
            ),
        }
        (self.output_dir / "config.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.log(f"已生成 {len(manifest)} 个 LF 全域探索任务")
        self._emit("domain_prepared", {"manifest": manifest, "output_dir": self.output_dir})
        return manifest

    def build_preview(self) -> Dict:
        self.prepare()
        result = self.campaign.build_preview()
        self._emit("domain_preview_built", result)
        return result

    def approve_preview(self) -> Path:
        path = self.campaign.approve_preview()
        self._emit("domain_preview_approved", str(path))
        return path

    def _load_curves(self, manifest: pd.DataFrame) -> Dict[str, Mapping]:
        responses: Dict[str, Mapping] = {}
        curve_frames = []
        for task in manifest.to_dict("records"):
            path = self.layout["cst_jobs"] / str(task["task_id"]) / "s11.csv"
            if not path.exists():
                continue
            frame = pd.read_csv(path).sort_values("frequency")
            response = build_s11_response(frame["frequency"], frame["ReS11"], frame["ImS11"])
            responses[str(task["task_id"])] = response
            exported = frame.copy()
            exported.insert(0, "task_id", str(task["task_id"]))
            exported.insert(0, "design_id", str(task["design_id"]))
            exported.insert(2, "fidelity", str(task["fidelity"]))
            curve_frames.append(exported)
        if curve_frames:
            pd.concat(curve_frames, ignore_index=True).to_csv(
                self.output_dir / "domain_s11_curves.csv", index=False
            )
        return responses

    def _evaluations(self, manifest: pd.DataFrame) -> pd.DataFrame:
        responses = self._load_curves(manifest)
        records = []
        names = list(self.parameter_bounds)
        for task in manifest.to_dict("records"):
            task_id = str(task["task_id"])
            if task_id not in responses:
                continue
            records.append(
                {
                    "design_id": str(task["design_id"]),
                    "task_id": task_id,
                    "fidelity": str(task["fidelity"]),
                    "domain_phase": str(task.get("domain_phase", "")),
                    "domain_purpose": str(task.get("domain_purpose", "")),
                    "domain_round": int(task.get("domain_round", 0)),
                    **{name: float(task[name]) for name in names},
                    "objective": evaluate_response_metric(
                        responses[task_id], self.objective_settings
                    ),
                }
            )
        frame = pd.DataFrame(records)
        frame.to_csv(self.output_dir / "domain_evaluations.csv", index=False)
        return frame

    def _append_unique(self, manifest: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
        existing = set(manifest["task_id"].astype(str))
        unique = []
        for row in rows:
            key = str(row["task_id"])
            if key not in existing:
                unique.append(row)
                existing.add(key)
        if not unique:
            return manifest
        return pd.concat([manifest, pd.DataFrame(unique)], ignore_index=True)

    def run(self, resume: bool = True) -> DomainDiscoveryResult:
        manifest = self.prepare()
        state_path = self.output_dir / "run_state.json"
        if resume and state_path.exists() and (manifest["status"] == "completed").all():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                finished = state.get("fingerprint") == self.identity and state.get("hf_loop_finished", False)
            except (OSError, ValueError):
                finished = False
            if finished and all((self.layout["cst_jobs"] / str(task_id) / "s11.csv").exists() for task_id in manifest["task_id"]):
                self.log("全部范围搜索任务已完成，恢复已有结果，不新增仿真")
                return self.analyze(manifest)
        manifest = self.campaign.run_task_manifest(
            manifest, self.manifest_path, resume=resume, require_calibration=False
        )
        if self.campaign.stop_requested:
            raise InterruptedError("设计域发现已安全停止，可以稍后续跑")

        prior = self.morris_result.parameter_sensitivity if self.morris_result is not None else None
        history = []
        result = None
        for round_index in range(int(self.discovery_settings.adaptive_rounds) + 1):
            evaluations = self._evaluations(manifest)
            lf = evaluations.loc[evaluations["fidelity"] == "lf"].copy()
            result = discover_parameter_domain(
                lf,
                self.parameter_bounds,
                self.discovery_settings,
                morris_assessment=prior,
                validator=self.geometry_validator,
            )
            history.append(
                {
                    "round": round_index,
                    "lf_samples": len(lf),
                    "best_objective": float(lf["objective"].min()),
                    "cv_rmse": result.cross_validation_rmse,
                    "certificate_score": result.certificate["score"],
                }
            )
            self.log(
                f"自适应轮次 {round_index}：LF={len(lf)}，best={lf['objective'].min():.6g}，"
                f"CV-RMSE={result.cross_validation_rmse:.6g}"
            )
            if round_index >= int(self.discovery_settings.adaptive_rounds):
                break
            existing_round = (manifest["domain_phase"] == "adaptive_infill") & (
                manifest["domain_round"] == round_index + 1
            )
            if existing_round.any():
                # A interrupted round already has its budgeted designs. The
                # initial resume executed any pending tasks; don't generate a
                # different set from the newly enlarged dataset.
                continue
            infill = result.infill_points.copy()
            rows = self._task_rows(infill, "lf", "adaptive_infill", round_index + 1)
            enlarged = self._append_unique(manifest, rows)
            if len(enlarged) == len(manifest):
                break
            manifest = enlarged
            manifest.to_csv(self.manifest_path, index=False)
            manifest = self.campaign.run_task_manifest(
                manifest, self.manifest_path, resume=True, require_calibration=False
            )
            if self.campaign.stop_requested:
                raise InterruptedError("设计域发现已安全停止，可以稍后续跑")

        assert result is not None

        fixed = result.parameter_assessment.loc[
            ~result.parameter_assessment["selected"], "parameter"
        ].tolist()
        forced_parameters: list[str] = []
        if fixed:
            evaluations = self._evaluations(manifest)
            lf = evaluations.loc[evaluations["fidelity"] == "lf"].copy()
            base = lf.loc[lf["objective"].idxmin()]
            recheck_designs = []
            for name in fixed:
                lower, upper = self.parameter_bounds[name]
                for fraction in (0.0, 0.25, 0.75, 1.0):
                    values = {
                        parameter: float(base[parameter])
                        for parameter in self.parameter_bounds
                    }
                    values[name] = lower + fraction * (upper - lower)
                    if self.geometry_validator is not None and not self.geometry_validator(values):
                        continue
                    recheck_designs.append(
                        {
                            "design_id": f"fixed_recheck_{name}_{fraction:.2f}",
                            **values,
                        }
                    )
            recheck_rows = self._task_rows(
                pd.DataFrame(recheck_designs), "lf", "fixed_parameter_recheck", 0
            )
            enlarged = self._append_unique(manifest, recheck_rows)
            if len(enlarged) > len(manifest):
                manifest = enlarged
                manifest.to_csv(self.manifest_path, index=False)
                manifest = self.campaign.run_task_manifest(
                    manifest, self.manifest_path, resume=True, require_calibration=False
                )
                if self.campaign.stop_requested:
                    raise InterruptedError("设计域发现已安全停止，可以稍后续跑")
                evaluations = self._evaluations(manifest)
                lf = evaluations.loc[evaluations["fidelity"] == "lf"].copy()
                incumbent = float(
                    lf.loc[lf["domain_phase"] != "fixed_parameter_recheck", "objective"].min()
                )
                for name in fixed:
                    subset = lf.loc[
                        lf["design_id"].astype(str).str.startswith(f"fixed_recheck_{name}_")
                    ]
                    if not subset.empty and float(subset["objective"].min()) < (
                        incumbent - float(result.objective_tolerance)
                    ):
                        forced_parameters.append(name)
                result = discover_parameter_domain(
                    lf,
                    self.parameter_bounds,
                    self.discovery_settings,
                    morris_assessment=prior,
                    forced_parameters=forced_parameters,
                    validator=self.geometry_validator,
                )
            result.certificate["fixed_parameters_rechecked"] = True
            result.certificate["parameters_reactivated_by_recheck"] = forced_parameters
            result.certificate["score"] = min(
                100, int(result.certificate["score"]) + 10
            )
        (self.output_dir / "forced_parameters.json").write_text(
            json.dumps(forced_parameters, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pd.DataFrame(history).to_csv(self.output_dir / "adaptive_history.csv", index=False)

        # Paired HF verification uses designs already evaluated at LF: the best
        # points plus adversarial outside-range points.  This directly checks
        # whether the LF-defined domain transfers to the fine mesh.
        if int(self.discovery_settings.hf_validation_samples) > 0:
            evaluations = self._evaluations(manifest)
            lf = evaluations.loc[evaluations["fidelity"] == "lf"].sort_values("objective")
            requested = int(self.discovery_settings.hf_validation_samples)
            best_count = max(1, requested // 2)
            selected = [lf.iloc[index] for index in range(min(best_count, len(lf)))]
            # Verify promising outside-range designs, not the worst LF designs.
            outside = np.zeros(len(lf), dtype=bool)
            proposed = result.recommended_ranges.set_index("parameter")
            for name in self.parameter_bounds:
                outside |= (lf[name].to_numpy() < proposed.loc[name, "recommended_lower"]) | (
                    lf[name].to_numpy() > proposed.loc[name, "recommended_upper"]
                )
            adversarial = lf.loc[outside].sort_values("objective")
            for _, row in adversarial.iterrows():
                if len(selected) >= requested:
                    break
                if str(row["task_id"]) not in {str(value["task_id"]) for value in selected}:
                    selected.append(row)
            for _, row in lf.iterrows():
                if len(selected) >= requested:
                    break
                if str(row["task_id"]) not in {str(value["task_id"]) for value in selected}:
                    selected.append(row)
            hf_design = pd.DataFrame(selected)
            if not hf_design.empty:
                hf_design["design_id"] = [f"hf_verify_{value}" for value in hf_design["design_id"]]
                hf_rows = self._task_rows(hf_design, "hf", "hf_validation", 0)
                for row, (_, source) in zip(hf_rows, hf_design.iterrows()):
                    row["paired_lf_task_id"] = str(source["task_id"])
                manifest = self._append_unique(manifest, hf_rows)
                manifest.to_csv(self.manifest_path, index=False)
                manifest = self.campaign.run_task_manifest(
                    manifest, self.manifest_path, resume=True, require_calibration=False
                )
                if self.campaign.stop_requested:
                    raise InterruptedError("设计域发现已安全停止，可以稍后续跑")

        state_path.write_text(json.dumps({
            "fingerprint": self.identity, "adaptive_loop_finished": True,
            "fixed_rechecks_finished": True, "hf_loop_finished": True,
        }, indent=2), encoding="utf-8")
        self.result = self.analyze(manifest)
        return self.result

    def analyze(self, manifest: Optional[pd.DataFrame] = None) -> DomainDiscoveryResult:
        if manifest is None:
            if not self.manifest_path.exists():
                raise FileNotFoundError("尚未生成设计域发现任务")
            manifest = pd.read_csv(self.manifest_path)
        evaluations = self._evaluations(manifest)
        if evaluations.empty:
            raise FileNotFoundError("尚未找到设计域发现的 CST 输出")
        lf = evaluations.loc[evaluations["fidelity"] == "lf"].copy()
        if lf.empty:
            raise FileNotFoundError("尚未找到设计域发现的 LF CST 输出")
        prior = self.morris_result.parameter_sensitivity if self.morris_result is not None else None
        forced_path = self.output_dir / "forced_parameters.json"
        forced_parameters = []
        if forced_path.exists():
            try:
                forced_parameters = list(json.loads(forced_path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                forced_parameters = []
        result = discover_parameter_domain(
            lf,
            self.parameter_bounds,
            self.discovery_settings,
            morris_assessment=prior,
            forced_parameters=forced_parameters,
            validator=self.geometry_validator,
        )
        fixed_rechecks = int((lf["domain_phase"] == "fixed_parameter_recheck").sum())
        if fixed_rechecks:
            result.certificate["fixed_parameters_rechecked"] = True
            result.certificate["fixed_parameter_recheck_count"] = fixed_rechecks
            result.certificate["parameters_reactivated_by_recheck"] = forced_parameters
            result.certificate["score"] = min(
                100, int(result.certificate["score"]) + 10
            )

        verification_records = []
        if "paired_lf_task_id" in manifest.columns:
            task_lookup = evaluations.set_index("task_id")
            for task in manifest.loc[manifest["fidelity"].astype(str) == "hf"].to_dict("records"):
                hf_id = str(task["task_id"])
                lf_id = str(task.get("paired_lf_task_id", ""))
                if hf_id not in task_lookup.index or lf_id not in task_lookup.index:
                    continue
                hf_row, lf_row = task_lookup.loc[hf_id], task_lookup.loc[lf_id]
                verification_records.append(
                    {
                        "hf_task_id": hf_id,
                        "lf_task_id": lf_id,
                        "lf_objective": float(lf_row["objective"]),
                        "hf_objective": float(hf_row["objective"]),
                        "error": float(hf_row["objective"] - lf_row["objective"]),
                    }
                )
        verification = pd.DataFrame(verification_records)
        hf_metrics = {}
        if len(verification) >= 3:
            rmse = float(np.sqrt(np.mean(verification["error"] ** 2)))
            lf_rank = verification["lf_objective"].rank().to_numpy(dtype=float)
            hf_rank = verification["hf_objective"].rank().to_numpy(dtype=float)
            rank_correlation = (
                float(np.corrcoef(lf_rank, hf_rank)[0, 1])
                if np.std(lf_rank) > 0 and np.std(hf_rank) > 0 else None
            )
            passed = bool(
                rank_correlation is not None and np.isfinite(rank_correlation)
                and rank_correlation >= 0.70
                and rmse <= max(2.0 * result.objective_tolerance, 1e-9)
            )
            hf_metrics = {
                "pairs": int(len(verification)),
                "rmse": rmse,
                "rank_correlation": rank_correlation,
                "passed": passed,
            }
            result.certificate["hf_validated"] = passed
            result.certificate["hf_metrics"] = hf_metrics
            if passed:
                result.certificate["score"] = min(100, int(result.certificate["score"]) + 10)
        verification.to_csv(self.output_dir / "lf_hf_verification.csv", index=False)

        score = int(result.certificate["score"])
        if result.certificate.get("hf_validated") and score >= 80:
            result.certificate["level"] = "High"
        elif score >= 55:
            result.certificate["level"] = "Medium"
        else:
            result.certificate["level"] = "Low"
        complete = set(manifest["task_id"].astype(str)).issubset(set(evaluations["task_id"].astype(str)))
        hf = evaluations.loc[evaluations["fidelity"] == "hf"].copy()
        complete = complete and len(hf) >= self.discovery_settings.hf_validation_samples
        if self.discovery_settings.adaptive_rounds > 0:
            state_path = self.output_dir / "run_state.json"
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                complete = complete and state.get("fingerprint") == self.identity and state.get("adaptive_loop_finished", False)
            except (OSError, ValueError):
                complete = False
        finalize_range_evidence(result, self.parameter_bounds, hf, complete)
        result.certificate["engineering_domain"] = self.engineering_domain.to_dict()
        result.certificate["morris_prior_same_domain"] = self.morris_prior_same_domain
        if not self.morris_prior_same_domain:
            result.certificate["sensitivity_scope_note"] = "范围发生变化，原 Morris 排名不作为新域的量化先验；在新域重算 DGSM，保留全部候选维度"
        if self.objective_settings.metric == "worst_s11_db" and not hf.empty:
            result.certificate["power_floor_assessment"] = s11_power_floor_assessment(
                float(hf["objective"].min()), self.engineering_domain.reflected_power_tolerance,
                self.engineering_domain.hf_error_bound_db,
            )
        if result.certificate["claim_type"] == "original_domain_retained":
            result.certificate["range_status"] = "保留有限工程可行范围；尚未收敛/证据不足，不宣称全局最优" if complete else "任务未完成，保留工程范围"
        self._save(result, hf_metrics)
        self.log(
            f"设计域发现完成：{result.certificate['range_status']}（证据等级 {result.certificate['level']}，非概率），"
            f"敏感参数 {', '.join(result.parameter_assessment.loc[result.parameter_assessment['selected'], 'parameter'])}"
        )
        self.result = result
        self._emit("domain_completed", result)
        return result

    def _save(self, result: DomainDiscoveryResult, hf_metrics: Mapping) -> None:
        result.parameter_assessment.to_csv(
            self.output_dir / "parameter_assessment.csv", index=False
        )
        result.recommended_ranges.to_csv(
            self.output_dir / "recommended_ranges.csv", index=False
        )
        result.candidate_predictions.to_csv(
            self.output_dir / "candidate_predictions.csv", index=False
        )
        result.challenge_points.to_csv(self.output_dir / "challenge_points.csv", index=False)
        if not result.partition_cells.empty:
            result.partition_cells.to_csv(self.output_dir / "partition_bounds.csv", index=False)
        summary = {
            "sensitive_parameters": result.parameter_assessment.loc[
                result.parameter_assessment["selected"], "parameter"
            ].tolist(),
            "best_observed": result.best_observed.to_dict(),
            "cv_rmse": result.cross_validation_rmse,
            "objective_tolerance": result.objective_tolerance,
            "certificate": result.certificate,
            "hf_validation": dict(hf_metrics),
        }
        (self.output_dir / "domain_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
        )

        selected = result.recommended_ranges.loc[result.recommended_ranges["selected"]]
        if not selected.empty:
            figure, axis = plt.subplots(figsize=(8, max(3.5, 0.55 * len(selected))))
            y = np.arange(len(selected))
            original_low = selected["original_lower"].to_numpy(dtype=float)
            original_high = selected["original_upper"].to_numpy(dtype=float)
            recommended_low = selected["recommended_lower"].to_numpy(dtype=float)
            recommended_high = selected["recommended_upper"].to_numpy(dtype=float)
            normalized_low = (recommended_low - original_low) / (original_high - original_low)
            normalized_width = (recommended_high - recommended_low) / (original_high - original_low)
            axis.barh(y, np.ones(len(y)), color="#dce6ef", label="Original domain")
            axis.barh(y, normalized_width, left=normalized_low, color="#1261a0", label="Recommended")
            axis.set_yticks(y, selected["parameter"])
            axis.set_xlim(0, 1)
            axis.set_xlabel("Normalized original parameter range")
            axis.set_title("Conservative sensitive-parameter ranges")
            axis.legend(loc="best")
            axis.grid(axis="x", alpha=0.25)
            figure.tight_layout()
            figure.savefig(self.output_dir / "recommended_ranges.png", dpi=180)
            plt.close(figure)

    def stop(self) -> None:
        self.campaign.request_stop()
