"""Coordinate optimization, reproducible artifacts, and existing HF CST validation."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from shared.config import initialize_workspace
from shared.constraints import design_validator

from .candidate import (
    Candidate,
    build_s11_response,
    maximum_contiguous_bandwidth,
    response_frame,
)
from .objective import S11Objective
from .optimizer import AntennaOptimizer, OptimizationResult, OptimizationSettings
from .surrogate import SurrogateInterface


EventCallback = Callable[[str, object], None]


class OptimizationController:
    def __init__(
        self,
        config: Mapping,
        surrogate: SurrogateInterface,
        settings: OptimizationSettings,
        event_callback: Optional[EventCallback] = None,
        campaign_controller_factory: Optional[Callable] = None,
    ):
        self.config = config
        self.surrogate = surrogate
        if surrogate.metadata.get("fidelity") is not None:
            from windows_cst_runner.wsl_predictor import validate_model_config
            validate_model_config(surrogate.metadata, config)
        self.settings = settings
        self.event_callback = event_callback or (lambda _event, _payload: None)
        self.campaign_controller_factory = campaign_controller_factory
        layout = initialize_workspace(config)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.output_dir = layout["optimization"] / timestamp
        suffix = 1
        while self.output_dir.exists():
            self.output_dir = layout["optimization"] / f"{timestamp}_{suffix:02d}"
            suffix += 1
        self.output_dir.mkdir(parents=True)
        self.log_path = self.output_dir / "optimization_log.txt"
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.result: Optional[OptimizationResult] = None
        self.verification: Optional[Dict] = None

    def _emit(self, event: str, payload) -> None:
        self.event_callback(event, payload)

    def log(self, message: str) -> None:
        text = f"[{time.strftime('%H:%M:%S')}] {message}"
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
        self._emit("log", text)

    def pause(self) -> None:
        self.pause_event.set()
        self.log("Optimization paused; the current model batch will finish safely")

    def resume(self) -> None:
        self.pause_event.clear()
        self.log("Optimization resumed")

    def stop(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()
        self.log("Stop requested; no new PSO iteration will start")

    def _dataset_version(self) -> str:
        layout = initialize_workspace(self.config)
        digest = hashlib.sha256()
        found = False
        for name in ("lf_dataset.csv", "hf_dataset.csv", "test_dataset.csv"):
            path = layout["datasets"] / name
            if not path.exists():
                continue
            found = True
            digest.update(name.encode("utf-8"))
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024*1024), b""):
                    digest.update(chunk)
        return digest.hexdigest() if found else "not_available"

    def _save_config(self) -> None:
        payload = {
            "schema_version": 1,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "random_seed": int(self.settings.pso.random_seed),
            "model_path": self.surrogate.metadata.get("model_path"),
            "model_version": self.surrogate.metadata.get("model_version", "unknown"),
            "dataset_version": self._dataset_version(),
            "model_metadata": dict(self.surrogate.metadata),
            "optimization": self.settings.to_dict(),
        }
        with (self.output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)

    def run(self) -> OptimizationResult:
        self._save_config()
        self.log(f"Loaded MFSNN model: {self.surrogate.metadata.get('model_path')}")
        self.log(
            f"Starting PSO: population={self.settings.pso.population_size}, "
            f"iterations={self.settings.pso.iterations}, seed={self.settings.pso.random_seed}"
        )
        optimizer = AntennaOptimizer(self.surrogate, self.settings, design_validator(self.config))
        for warning in optimizer.warnings:
            self.log("WARNING: " + warning)

        def progress(state, candidate):
            self.log(
                f"Iteration {state.iteration}/{state.total_iterations} "
                f"best fitness={state.best_fitness:.6f} dB, "
                f"worst S11={candidate.worst_s11_db:.6f} dB"
            )
            self._emit("progress", {"state": state, "candidate": candidate})

        self.result = optimizer.run(
            progress_callback=progress,
            pause_event=self.pause_event,
            stop_event=self.stop_event,
        )
        self._save_optimization_result(self.result)
        self.log(
            "PSO completed{}; best: {}".format(
                " after stop request" if self.result.pso_result.stopped else "",
                ", ".join(
                    f"{name}={value:.6g}" for name, value in self.result.best.parameters.items()
                ),
            )
        )
        self.log(f"Predicted worst S11={self.result.best.worst_s11_db:.6f} dB")
        self._emit("completed", self.result)
        return self.result

    def _save_optimization_result(self, result: OptimizationResult) -> None:
        history_records = []
        from shared.affine_domain import AffineDomain
        domain_data = self.surrogate.metadata.get("model_domain")
        domain = AffineDomain.from_dict(domain_data) if domain_data else None
        for state in result.pso_result.history:
            parameters = dict(result.settings.baseline_parameters)
            latent = {}
            if domain is not None:
                parameters.update(domain.parameter_dict(state.best_position))
                latent = {f"latent_z{i+1}": float(value) for i, value in enumerate(state.best_position)}
            else:
                parameters.update(
                    {
                        name: float(value)
                        for name, value in zip(result.settings.parameter_bounds, state.best_position)
                    }
                )
            history_records.append(
                {
                    "iteration": state.iteration,
                    "best_fitness": state.best_fitness,
                    "population_best_fitness": state.population_best_fitness,
                    "mean_fitness": state.mean_fitness,
                    "evaluations": state.evaluations,
                    **parameters,
                    **latent,
                }
            )
        pd.DataFrame(history_records).to_csv(self.output_dir / "pso_history.csv", index=False)
        pd.DataFrame([item.to_record() for item in result.top_candidates]).to_csv(
            self.output_dir / "top_candidates.csv", index=False
        )
        target_reached = result.best.worst_s11_db <= result.settings.objective.target_s11_db
        best_payload = {
            "parameters": result.best.parameters,
            "complete_parameters": {**self.config["antenna"].get("fixed", {}), **result.best.parameters},
            "fidelity_settings": self.config["fidelity"],
            "fitness": result.best.fitness,
            "predicted_worst_s11_db": result.best.worst_s11_db,
            "target_s11_db": result.settings.objective.target_s11_db,
            "target_reached_by_surrogate": target_reached,
            "baseline_parameters": result.baseline.parameters,
            "baseline_worst_s11_db": result.baseline.worst_s11_db,
            "predicted_improvement_db": (
                result.baseline.worst_s11_db - result.best.worst_s11_db
            ),
            "optimization_seconds": result.duration_seconds,
            "mfsnn_prediction_seconds": result.prediction_seconds,
            "iterations_completed": result.pso_result.iterations_completed,
            "evaluations": result.pso_result.evaluations,
            "model_batch_requests": result.model_batch_requests,
            "design_curves_predicted": result.design_curves_predicted,
            "network_rows_predicted": result.network_rows_predicted,
            "invalid_geometry_candidates": result.invalid_geometry_candidates,
            "stopped": result.pso_result.stopped,
        }
        with (self.output_dir / "best_parameters.json").open("w", encoding="utf-8") as handle:
            json.dump(best_payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        response_frame(result.best.response).to_csv(
            self.output_dir / "mfsnn_prediction.csv", index=False
        )
        self._plot_convergence(result)
        self._plot_prediction_only(result)

    def _plot_convergence(self, result: OptimizationResult) -> None:
        from matplotlib.figure import Figure

        figure = Figure(figsize=(8, 4.6), dpi=120)
        axis = figure.subplots()
        axis.plot(
            [item.iteration for item in result.pso_result.history],
            [item.best_fitness for item in result.pso_result.history],
            color="#1261a0",
            linewidth=2,
        )
        axis.set_xlabel("PSO Iteration")
        axis.set_ylabel("Best Fitness")
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(self.output_dir / "convergence.png", dpi=180)

    def _plot_prediction_only(self, result: OptimizationResult) -> None:
        from matplotlib.figure import Figure

        figure = Figure(figsize=(9, 5), dpi=120)
        axis = figure.subplots()
        axis.plot(
            result.baseline.response["frequency"],
            result.baseline.response["s11_db"],
            color="#777777",
            label="Before MFSNN",
        )
        axis.plot(
            result.best.response["frequency"],
            result.best.response["s11_db"],
            color="#1261a0",
            linewidth=2,
            label="Optimized MFSNN",
        )
        axis.axhline(
            result.settings.objective.target_s11_db,
            color="#d1495b",
            linestyle=":",
            label=f"Target {result.settings.objective.target_s11_db:g} dB",
        )
        axis.set_xlabel("Frequency (GHz)")
        axis.set_ylabel("S11 (dB)")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(self.output_dir / "s11_comparison.png", dpi=180)

    def _find_existing_hf(self, parameters: Mapping[str, float]) -> Optional[pd.DataFrame]:
        jobs = initialize_workspace(self.config)["cst_jobs"]
        if not jobs.exists():
            return None
        for job_path in jobs.glob("*/job.json"):
            try:
                job = json.loads(job_path.read_text(encoding="utf-8"))
                if str(job.get("fidelity")) != "hf":
                    continue
                if (job.get("antenna") != self.config["antenna"]
                        or job.get("mesh") != self.config["fidelity"]["hf"]
                        or job.get("frequency") != self.config["frequency"]):
                    continue
                design = job.get("design", {})
                if any(
                    name not in design or abs(float(design[name]) - float(value)) > 1e-8
                    for name, value in parameters.items()
                ):
                    continue
                s11_path = job_path.with_name("s11.csv")
                status_path = job_path.with_name("status.json")
                if s11_path.exists() and status_path.exists():
                    status = json.loads(status_path.read_text(encoding="utf-8"))
                    if status.get("status") == "completed":
                        return pd.read_csv(s11_path)
            except (OSError, ValueError, KeyError):
                continue
        return None

    def _training_best(self) -> Optional[tuple[str, Dict, Dict]]:
        dataset_dir = initialize_workspace(self.config)["datasets"]
        objective = S11Objective(self.settings.objective)
        for filename in ("hf_dataset.csv",):
            path = dataset_dir / filename
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            required = {"design_id", "frequency", "ReS11", "ImS11"}
            if not required.issubset(frame.columns):
                continue
            best = None
            for design_id, curve in frame.groupby("design_id", sort=False):
                response = build_s11_response(
                    curve["frequency"], curve["ReS11"], curve["ImS11"]
                )
                score = objective.evaluate(response)
                if best is None or score.fitness < best[0]:
                    parameters = {
                        name: float(curve.iloc[0][name])
                        for name in self.surrogate.metadata["design_columns"]
                        if name in curve.columns
                    }
                    best = (score.fitness, str(design_id), parameters, response)
            if best is not None:
                return best[1], best[2], best[3]
        return None

    @staticmethod
    def _interpolate(response: Mapping, frequency) -> np.ndarray:
        return np.interp(
            np.asarray(frequency, dtype=float),
            np.asarray(response["frequency"], dtype=float),
            np.asarray(response["s11_db"], dtype=float),
        )

    def verify_best(self, rank: int = 1) -> Dict:
        if self.result is None:
            raise RuntimeError("Run PSO before CST HF verification")
        if self.campaign_controller_factory is None:
            raise RuntimeError("No CST campaign controller is configured")
        if rank < 1 or rank > len(self.result.top_candidates):
            raise ValueError(f"Candidate rank must be 1..{len(self.result.top_candidates)}")
        candidate = self.result.top_candidates[rank - 1]
        self.log(f"Preparing CST project for candidate rank {rank}")
        campaign = self.campaign_controller_factory(
            progress_callback=lambda message, current, total: self._emit(
                "cst_progress", {"message": message, "current": current, "total": total}
            ),
            log_callback=self.log,
        )
        self.log("Updating antenna geometry and running high-fidelity simulation")
        started = time.perf_counter()
        status = campaign.validate_prediction(candidate.parameters)
        elapsed = time.perf_counter() - started
        self.log("Exporting CST S11 and building comparison")
        cst_frame = pd.read_csv(status["s11_csv"])
        cst_response = build_s11_response(
            cst_frame["frequency"], cst_frame["ReS11"], cst_frame["ImS11"]
        )
        prediction_frequency = np.asarray(candidate.response["frequency"], dtype=float)
        if (
            prediction_frequency.min() < cst_response["frequency"].min() - 1e-9
            or prediction_frequency.max() > cst_response["frequency"].max() + 1e-9
        ):
            raise ValueError(
                "CST HF frequency range does not cover the optimization band. "
                "Update the CST/model frequency configuration before verification."
            )
        cst_db = self._interpolate(cst_response, prediction_frequency)
        objective = S11Objective(self.settings.objective)
        raw_frequency = cst_response["frequency"]
        hf_frequency = np.unique(np.r_[self.settings.objective.start_ghz,
            raw_frequency[(raw_frequency > self.settings.objective.start_ghz)
                          & (raw_frequency < self.settings.objective.stop_ghz)],
            self.settings.objective.stop_ghz])
        hf_band = build_s11_response(hf_frequency,
            np.interp(hf_frequency, raw_frequency, cst_response["re_s11"]),
            np.interp(hf_frequency, raw_frequency, cst_response["im_s11"]))
        # Acceptance must retain every real HF point. The aligned prediction
        # grid is useful for errors/overlays, but may hide an HF peak.
        cst_evaluation = objective.evaluate(cst_response)
        if not np.isfinite(cst_evaluation.fitness):
            raise ValueError("CST HF response is invalid or does not cover the complete target band")
        pred_evaluation = objective.evaluate(candidate.response)
        pred_bandwidth, pred_ranges = maximum_contiguous_bandwidth(
            prediction_frequency,
            candidate.response["s11_db"],
            self.settings.objective.target_s11_db,
        )
        cst_bandwidth, cst_ranges = maximum_contiguous_bandwidth(
            hf_frequency, hf_band["s11_db"], self.settings.objective.target_s11_db
        )
        comparison_frequency = np.unique(np.r_[prediction_frequency, hf_frequency])
        comparison_hf = build_s11_response(comparison_frequency,
            np.interp(comparison_frequency, raw_frequency, cst_response["re_s11"]),
            np.interp(comparison_frequency, raw_frequency, cst_response["im_s11"]))
        comparison = pd.DataFrame(
            {
                "frequency": comparison_frequency,
                "mfsnn_optimized_s11_db": self._interpolate(candidate.response, comparison_frequency),
                "cst_hf_optimized_s11_db": comparison_hf["s11_db"],
                "before_mfsnn_s11_db": self._interpolate(
                    self.result.baseline.response, comparison_frequency
                ),
            }
        )
        baseline_cst = self._find_existing_hf(self.result.baseline.parameters)
        if baseline_cst is not None:
            baseline_response = build_s11_response(
                baseline_cst["frequency"], baseline_cst["ReS11"], baseline_cst["ImS11"]
            )
            comparison["original_cst_s11_db"] = self._interpolate(
                baseline_response, comparison_frequency
            )
        training_best = self._training_best()
        training_best_payload = None
        if training_best is not None:
            design_id, parameters, response = training_best
            comparison["training_dataset_best_s11_db"] = self._interpolate(
                response, comparison_frequency
            )
            training_best_payload = {"design_id": design_id, "parameters": parameters}
        comparison.to_csv(self.output_dir / "comparison.csv", index=False)
        response_frame(cst_response).to_csv(self.output_dir / "cst_hf_result.csv", index=False)
        errors = np.asarray(candidate.response["s11_db"]) - cst_db
        target_reached = cst_evaluation.worst_s11_db <= self.settings.objective.target_s11_db
        metrics = {
            "candidate_rank": rank,
            "optimized_parameters": candidate.parameters,
            "complete_optimized_parameters": {**self.config["antenna"].get("fixed", {}), **candidate.parameters},
            "predicted_worst_s11_db": pred_evaluation.worst_s11_db,
            "cst_worst_s11_db": cst_evaluation.worst_s11_db,
            "worst_s11_prediction_error_db": (
                pred_evaluation.worst_s11_db - cst_evaluation.worst_s11_db
            ),
            "curve_rmse_db": float(np.sqrt(np.mean(errors**2))),
            "curve_mae_db": float(np.mean(np.abs(errors))),
            "predicted_bandwidth_below_target_ghz": pred_bandwidth,
            "cst_bandwidth_below_target_ghz": cst_bandwidth,
            "predicted_matching_ranges_ghz": pred_ranges,
            "cst_matching_ranges_ghz": cst_ranges,
            "target_s11_db": self.settings.objective.target_s11_db,
            "target_reached": target_reached,
            "acceptance_grid": "all_native_hf_points_in_target_band_with_endpoints",
            "hf_acceptance_points": cst_evaluation.matching_points,
            "continuous_band_certified": False,
            "status": "PASS" if target_reached else "FAIL",
            "cst_elapsed_seconds": elapsed,
            "cst_solver_seconds": status.get("solver_seconds"),
            "mfsnn_prediction_seconds": self.result.prediction_seconds,
            "optimization_seconds": self.result.duration_seconds,
            "baseline_predicted_worst_s11_db": self.result.baseline.worst_s11_db,
            "predicted_improvement_db": (
                self.result.baseline.worst_s11_db - candidate.worst_s11_db
            ),
            "training_dataset_best": training_best_payload,
            "cst_task_id": status.get("task_id"),
            "cst_project": status.get("project_path"),
        }
        with (self.output_dir / "verification_metrics.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(metrics, handle, indent=2, ensure_ascii=False, allow_nan=False)
        self._plot_final_comparison(comparison)
        self.verification = metrics
        self.log(
            f"CST finished; HF worst S11={cst_evaluation.worst_s11_db:.6f} dB; "
            f"status={'PASS' if target_reached else 'TARGET NOT REACHED'}"
        )
        self._emit("verification_completed", metrics)
        return metrics

    def _plot_final_comparison(self, comparison: pd.DataFrame) -> None:
        from matplotlib.figure import Figure

        labels = {
            "original_cst_s11_db": "Original CST S11",
            "training_dataset_best_s11_db": "Training Dataset Best S11",
            "before_mfsnn_s11_db": "Before MFSNN",
            "mfsnn_optimized_s11_db": "MFSNN Optimized Prediction",
            "cst_hf_optimized_s11_db": "CST HF Optimized Result",
        }
        figure = Figure(figsize=(10, 5.8), dpi=120)
        axis = figure.subplots()
        for column, label in labels.items():
            if column in comparison:
                axis.plot(comparison["frequency"], comparison[column], label=label)
        axis.axhline(
            self.settings.objective.target_s11_db,
            color="#d1495b",
            linestyle=":",
            linewidth=2,
            label=f"Target {self.settings.objective.target_s11_db:g} dB",
        )
        axis.set_xlabel("Frequency (GHz)")
        axis.set_ylabel("S11 (dB)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(self.output_dir / "s11_comparison.png", dpi=180)
