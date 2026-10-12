"""A deterministic, bounded implementation of standard particle swarm optimization."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass(frozen=True)
class PSOConfig:
    population_size: int = 30
    iterations: int = 100
    inertia_weight: float = 1.0
    inertia_weight_end: float = 0.2
    cognitive_coefficient: float = 1.4
    social_coefficient: float = 1.5
    velocity_limit: float = 0.8
    random_seed: int = 42

    def validate(self) -> None:
        if int(self.population_size) < 2:
            raise ValueError("PSO population_size must be at least 2")
        if int(self.iterations) < 1:
            raise ValueError("PSO iterations must be at least 1")
        for name, value in (
            ("inertia_weight", self.inertia_weight),
            ("inertia_weight_end", self.inertia_weight_end),
            ("cognitive_coefficient", self.cognitive_coefficient),
            ("social_coefficient", self.social_coefficient),
            ("velocity_limit", self.velocity_limit),
        ):
            if not np.isfinite(value) or float(value) < 0:
                raise ValueError(f"PSO {name} must be finite and non-negative")


@dataclass(frozen=True)
class PSOIteration:
    iteration: int
    total_iterations: int
    best_fitness: float
    best_position: np.ndarray
    population_best_fitness: float
    mean_fitness: float
    evaluations: int


@dataclass(frozen=True)
class PSOResult:
    best_position: np.ndarray
    best_fitness: float
    history: list[PSOIteration]
    iterations_completed: int
    evaluations: int
    stopped: bool


class ParticleSwarmOptimizer:
    def __init__(self, bounds, config: PSOConfig):
        config.validate()
        bounds = np.asarray(bounds, dtype=float)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds):
            raise ValueError("PSO bounds must have shape (n_parameters, 2)")
        if not np.all(np.isfinite(bounds)) or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("Every PSO lower bound must be finite and smaller than its upper bound")
        self.bounds = bounds
        self.config = config

    @staticmethod
    def _wait_if_paused(
        pause_event: Optional[threading.Event], stop_event: Optional[threading.Event]
    ) -> bool:
        while pause_event is not None and pause_event.is_set():
            if stop_event is not None and stop_event.is_set():
                return False
            time.sleep(0.05)
        return not (stop_event is not None and stop_event.is_set())

    def run(
        self,
        evaluator: Callable[[np.ndarray], np.ndarray],
        progress_callback: Optional[Callable[[PSOIteration], None]] = None,
        pause_event: Optional[threading.Event] = None,
        stop_event: Optional[threading.Event] = None,
        initial_positions: Optional[np.ndarray] = None,
    ) -> PSOResult:
        lower, upper = self.bounds[:, 0], self.bounds[:, 1]
        span = upper - lower
        rng = np.random.default_rng(int(self.config.random_seed))
        population = int(self.config.population_size)
        positions = rng.uniform(lower, upper, size=(population, len(lower))) if initial_positions is None else np.asarray(initial_positions, dtype=float).copy()
        if positions.shape != (population, len(lower)) or not np.isfinite(positions).all() or np.any(positions < lower-1e-9) or np.any(positions > upper+1e-9):
            raise ValueError("Invalid supplied PSO initial population")
        velocities = rng.uniform(-0.1 * span, 0.1 * span, size=positions.shape)
        personal_best = positions.copy()
        personal_fitness = np.full(population, np.inf, dtype=float)
        global_best = positions[0].copy()
        global_fitness = float("inf")
        history: list[PSOIteration] = []
        evaluations = 0
        stopped = False

        for iteration in range(1, int(self.config.iterations) + 1):
            if not self._wait_if_paused(pause_event, stop_event):
                stopped = True
                break
            fitness = np.asarray(evaluator(positions.copy()), dtype=float).reshape(-1)
            if fitness.shape != (population,):
                raise ValueError(
                    f"PSO evaluator returned {fitness.shape}; expected {(population,)}"
                )
            fitness = np.where(np.isfinite(fitness), fitness, np.inf)
            evaluations += population
            improved = fitness < personal_fitness
            personal_best[improved] = positions[improved]
            personal_fitness[improved] = fitness[improved]
            current_index = int(np.argmin(fitness))
            personal_index = int(np.argmin(personal_fitness))
            if personal_fitness[personal_index] < global_fitness:
                global_fitness = float(personal_fitness[personal_index])
                global_best = personal_best[personal_index].copy()
            if not np.isfinite(global_fitness):
                raise RuntimeError("All PSO candidates produced invalid fitness values")
            finite = fitness[np.isfinite(fitness)]
            state = PSOIteration(
                iteration=iteration,
                total_iterations=int(self.config.iterations),
                best_fitness=global_fitness,
                best_position=global_best.copy(),
                population_best_fitness=float(fitness[current_index]),
                mean_fitness=float(np.mean(finite)) if len(finite) else float("inf"),
                evaluations=evaluations,
            )
            history.append(state)
            if progress_callback:
                progress_callback(state)
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            if iteration == int(self.config.iterations):
                break
            r1 = rng.random(positions.shape)
            r2 = rng.random(positions.shape)
            progress = (
                (iteration - 1) / (int(self.config.iterations) - 1)
                if int(self.config.iterations) > 1
                else 1.0
            )
            inertia = float(self.config.inertia_weight) + progress * (
                float(self.config.inertia_weight_end)
                - float(self.config.inertia_weight)
            )
            velocities = (
                inertia * velocities
                + float(self.config.cognitive_coefficient)
                * r1
                * (personal_best - positions)
                + float(self.config.social_coefficient)
                * r2
                * (global_best - positions)
            )
            velocity_bound = float(self.config.velocity_limit) * span
            velocities = np.clip(velocities, -velocity_bound, velocity_bound)
            positions = np.clip(positions + velocities, lower, upper)

        return PSOResult(
            best_position=global_best,
            best_fitness=global_fitness,
            history=history,
            iterations_completed=len(history),
            evaluations=evaluations,
            stopped=stopped,
        )
