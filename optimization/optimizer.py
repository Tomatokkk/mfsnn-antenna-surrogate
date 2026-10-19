"""Surrogate-driven antenna optimizer that is independent of CST and GUI."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Mapping, Optional

import numpy as np

from .candidate import Candidate
from .objective import S11Objective, S11ObjectiveConfig
from .pso import PSOConfig, PSOIteration, PSOResult, ParticleSwarmOptimizer
from .surrogate import SurrogateInterface


@dataclass(frozen=True)
class OptimizationSettings:
    parameter_bounds: Dict[str, tuple[float, float]]
    baseline_parameters: Dict[str, float]
    objective: S11ObjectiveConfig = field(default_factory=S11ObjectiveConfig)
    pso: PSOConfig = field(default_factory=PSOConfig)
    top_n: int = 10
    evaluation_points: int = 121
    allow_extrapolation: bool = False
    adaptive: Dict[str, object] = field(
        default_factory=lambda: {
            "enabled": False,
            "implemented": False,
            "maximum_rounds": 3,
            "hf_samples_per_round": 5,
            "stop_when_target_reached": True,
        }
    )

    def validate(self, metadata: Mapping) -> list[str]:
        self.objective.validate()
        self.pso.validate()
        if int(self.top_n) < 1:
            raise ValueError("top_n must be at least 1")
        if int(self.evaluation_points) < 3:
            raise ValueError("evaluation_points must be at least 3")
        model_names = list(metadata["design_columns"])
        if not self.parameter_bounds:
            raise ValueError("At least one optimization parameter must be selected")
        unknown = [name for name in self.parameter_bounds if name not in model_names]
        missing_baseline = [name for name in model_names if name not in self.baseline_parameters]
        if unknown or missing_baseline:
            raise ValueError(
                f"Optimization/model mismatch; unknown={unknown}, missing baseline={missing_baseline}"
            )
        warnings = []
        model_bounds = metadata.get("bounds", {})
        for name in model_names:
            value = float(self.baseline_parameters[name])
            if not np.isfinite(value):
                raise ValueError(f"Non-finite baseline parameter: {name}")
            trained = model_bounds.get(name)
            if trained and not float(trained[0]) <= value <= float(trained[1]):
                warnings.append(f"Baseline {name}={value:g} exceeds training domain {trained}")
        for name, limits in self.parameter_bounds.items():
            lower, upper = map(float, limits)
            if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
                raise ValueError(f"Invalid optimization bounds for {name}: {limits}")
            trained = model_bounds.get(name)
            if trained and (
                lower < float(trained[0]) - 1e-12 or upper > float(trained[1]) + 1e-12
            ):
                warnings.append(
                    f"{name} range [{lower:g}, {upper:g}] exceeds training domain "
                    f"[{float(trained[0]):g}, {float(trained[1]):g}]"
                )
        frequency = metadata.get("frequency", {})
        trained_start = float(frequency.get("start_ghz", self.objective.start_ghz))
        trained_stop = float(frequency.get("stop_ghz", self.objective.stop_ghz))
        if (
            float(self.objective.start_ghz) < trained_start - 1e-12
            or float(self.objective.stop_ghz) > trained_stop + 1e-12
        ):
            warnings.append(
                "Optimization frequency band [{:g}, {:g}] GHz exceeds model domain "
                "[{:g}, {:g}] GHz".format(
                    self.objective.start_ghz,
                    self.objective.stop_ghz,
                    trained_start,
                    trained_stop,
                )
            )
        if warnings and not self.allow_extrapolation:
            raise ValueError(
                "Optimization range exceeds the surrogate training domain. "
                "Prediction reliability is not guaranteed.\n" + "\n".join(warnings)
            )
        return warnings

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class OptimizationResult:
    settings: OptimizationSettings
    baseline: Candidate
    best: Candidate
    top_candidates: list[Candidate]
    pso_result: PSOResult
    duration_seconds: float
    prediction_seconds: float
    model_batch_requests: int
    design_curves_predicted: int
    network_rows_predicted: int
    warnings: list[str]
    invalid_geometry_candidates: int = 0


class AntennaOptimizer:
    def __init__(self, surrogate: SurrogateInterface, settings: OptimizationSettings,
                 design_validator: Optional[Callable[[Mapping[str, float]], bool]] = None):
        self.surrogate = surrogate
        self.settings = settings
        self.design_validator = design_validator
        self.warnings = settings.validate(surrogate.metadata)
        self.parameter_names = list(settings.parameter_bounds)
        self.affine_domain = None
        if surrogate.metadata.get("model_domain"):
            from shared.affine_domain import AffineDomain
            self.affine_domain = AffineDomain.from_dict(surrogate.metadata["model_domain"])
            if set(self.parameter_names) != set(self.affine_domain.names):
                raise ValueError("耦合降维模型请保留全部原始参数；PSO会自动在联合坐标中搜索")
            self.affine_domain.encode([settings.baseline_parameters[name] for name in self.affine_domain.names])
        self.objective = S11Objective(settings.objective)
        self.frequencies = np.linspace(
            float(settings.objective.start_ghz),
            float(settings.objective.stop_ghz),
            int(settings.evaluation_points),
        )
        self._archive: Dict[tuple, Candidate] = {}
        self._evaluation_index = 0
        self._prediction_seconds = 0.0
        self._model_batch_requests = 0
        self._design_curves_predicted = 0
        self._invalid_geometry_candidates = 0

    def _predict_one(self, parameters):
        started = time.perf_counter()
        if self.design_validator and not self.design_validator(parameters):
            raise ValueError("设计违反天线几何约束，请先修改固定值或代表参数")
        if self.affine_domain is not None:
            self.affine_domain.encode([parameters[name] for name in self.affine_domain.names])
        self._model_batch_requests += 1
        self._design_curves_predicted += 1
        try:
            return self.surrogate.predict_s11(parameters, self.frequencies)
        finally:
            self._prediction_seconds += time.perf_counter() - started

    def _predict_many(self, parameters):
        started = time.perf_counter()
        self._model_batch_requests += 1
        self._design_curves_predicted += len(parameters)
        try:
            return self.surrogate.predict_batch(parameters, self.frequencies)
        finally:
            self._prediction_seconds += time.perf_counter() - started

    def _parameters(self, position) -> Dict[str, float]:
        values = {name: float(value) for name, value in self.settings.baseline_parameters.items()}
        if self.affine_domain is not None:
            values.update(self.affine_domain.parameter_dict(position))
            return values
        values.update(
            {name: float(value) for name, value in zip(self.parameter_names, position)}
        )
        return values

    def _candidate(self, parameters, response) -> Candidate:
        evaluation = self.objective.evaluate(response)
        self._evaluation_index += 1
        candidate = Candidate(
            parameters=dict(parameters),
            fitness=evaluation.fitness,
            worst_s11_db=evaluation.worst_s11_db,
            penalty=evaluation.penalty,
            response=response,
            evaluation_index=self._evaluation_index,
        )
        in_search_bounds = all(low <= parameters[name] <= high
                               for name, (low, high) in self.settings.parameter_bounds.items())
        previous = self._archive.get(candidate.key())
        if in_search_bounds and (previous is None or candidate.fitness < previous.fitness):
            self._archive[candidate.key()] = candidate
        return candidate

    def run(
        self,
        progress_callback: Optional[Callable[[PSOIteration, Candidate], None]] = None,
        pause_event: Optional[threading.Event] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> OptimizationResult:
        started = time.perf_counter()
        baseline_response = self._predict_one(self.settings.baseline_parameters)
        baseline = self._candidate(self.settings.baseline_parameters, baseline_response)
        latest: Dict[tuple, Candidate] = {}

        def evaluate(positions):
            designs = [self._parameters(position) for position in positions]
            valid_indices = [index for index, design in enumerate(designs)
                             if (self.design_validator is None or self.design_validator(design))
                             and (self.affine_domain is None or (
                                 self.affine_domain.contains([design[name] for name in self.affine_domain.names])
                                 and all(low <= design[name] <= high for name, (low, high) in self.settings.parameter_bounds.items())))]
            self._invalid_geometry_candidates += len(designs) - len(valid_indices)
            fitness = np.full(len(designs), np.inf)
            if not valid_indices:
                return fitness
            valid_designs = [designs[index] for index in valid_indices]
            responses = self._predict_many(valid_designs)
            if len(responses) != len(valid_designs):
                raise ValueError("Surrogate returned the wrong number of design curves")
            candidates = [
                self._candidate(parameters, response)
                for parameters, response in zip(valid_designs, responses)
            ]
            latest.clear()
            latest.update({candidate.key(): candidate for candidate in candidates})
            fitness[valid_indices] = [candidate.fitness for candidate in candidates]
            return fitness

        def on_iteration(state: PSOIteration):
            parameters = self._parameters(state.best_position)
            key = Candidate(parameters, 0.0, 0.0).key()
            candidate = latest.get(key) or self._archive.get(key)
            if candidate is None:
                response = self._predict_one(parameters)
                candidate = self._candidate(parameters, response)
            if progress_callback:
                progress_callback(state, candidate)

        bounds = np.asarray([self.settings.parameter_bounds[name] for name in self.parameter_names])
        initial_positions = None
        if self.affine_domain is not None:
            bounds = self.affine_domain.latent_bounds
            _, initial_positions = self.affine_domain.sample(self.settings.pso.population_size,
                self.settings.pso.random_seed, self.design_validator, stop_event,
                extra_limits=self.settings.parameter_bounds)
        baseline_in_bounds = all(low <= self.settings.baseline_parameters[name] <= high
                                 for name, (low, high) in self.settings.parameter_bounds.items())
        if baseline_in_bounds:
            if initial_positions is None:
                rng = np.random.default_rng(int(self.settings.pso.random_seed))
                initial_positions = rng.uniform(bounds[:, 0], bounds[:, 1],
                    size=(int(self.settings.pso.population_size), len(bounds)))
            initial_positions[0] = (self.affine_domain.encode(
                [self.settings.baseline_parameters[name] for name in self.affine_domain.names])
                if self.affine_domain is not None else
                [self.settings.baseline_parameters[name] for name in self.parameter_names])
        pso = ParticleSwarmOptimizer(bounds, self.settings.pso)
        pso_result = pso.run(
            evaluate,
            progress_callback=on_iteration,
            pause_event=pause_event,
            stop_event=stop_event,
            initial_positions=initial_positions,
        )
        best_parameters = self._parameters(pso_result.best_position)
        best_key = Candidate(best_parameters, 0.0, 0.0).key()
        best = self._archive.get(best_key)
        if best is None:
            best = self._candidate(
                best_parameters,
                self._predict_one(best_parameters),
            )
        ordered = sorted(self._archive.values(), key=lambda item: item.fitness)
        top_candidates = ordered[: int(self.settings.top_n)]
        for rank, candidate in enumerate(top_candidates, start=1):
            candidate.rank = rank
        return OptimizationResult(
            settings=self.settings,
            baseline=baseline,
            best=best,
            top_candidates=top_candidates,
            pso_result=pso_result,
            duration_seconds=time.perf_counter() - started,
            prediction_seconds=self._prediction_seconds,
            model_batch_requests=self._model_batch_requests,
            design_curves_predicted=self._design_curves_predicted,
            network_rows_predicted=(
                self._design_curves_predicted * int(self.settings.evaluation_points)
            ),
            warnings=self.warnings,
            invalid_geometry_candidates=self._invalid_geometry_candidates,
        )
