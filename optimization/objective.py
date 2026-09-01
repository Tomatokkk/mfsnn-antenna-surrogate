"""Configurable S11 objective functions independent of PSO and GUI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


MINIMIZE_MAXIMUM_S11 = "minimize_maximum_s11"
TARGET_BANDWIDTH = "target_bandwidth"
SUPPORTED_MODES = (MINIMIZE_MAXIMUM_S11, TARGET_BANDWIDTH)


@dataclass(frozen=True)
class S11ObjectiveConfig:
    start_ghz: float = 3.1
    stop_ghz: float = 10.6
    target_s11_db: float = -10.0
    mode: str = MINIMIZE_MAXIMUM_S11
    penalty_alpha: float = 0.01

    def validate(self) -> None:
        if not float(self.start_ghz) < float(self.stop_ghz):
            raise ValueError("Optimization start frequency must be lower than stop frequency")
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported S11 fitness mode: {self.mode}")
        if float(self.penalty_alpha) < 0:
            raise ValueError("penalty_alpha must be non-negative")


@dataclass(frozen=True)
class ObjectiveEvaluation:
    fitness: float
    worst_s11_db: float
    penalty: float
    matching_points: int


class S11Objective:
    def __init__(self, config: S11ObjectiveConfig):
        config.validate()
        self.config = config

    def evaluate(self, response: Mapping) -> ObjectiveEvaluation:
        frequency = np.asarray(response["frequency"], dtype=float)
        s11_db = np.asarray(response["s11_db"], dtype=float)
        mask = (
            np.isfinite(frequency)
            & np.isfinite(s11_db)
            & (frequency >= float(self.config.start_ghz) - 1e-12)
            & (frequency <= float(self.config.stop_ghz) + 1e-12)
        )
        if not np.any(mask):
            return ObjectiveEvaluation(float("inf"), float("inf"), float("inf"), 0)
        band_values = s11_db[mask]
        worst = float(np.max(band_values))
        excess = np.maximum(band_values - float(self.config.target_s11_db), 0.0)
        penalty = float(np.sum(excess**2))
        if self.config.mode == MINIMIZE_MAXIMUM_S11:
            fitness = worst
        else:
            fitness = worst + float(self.config.penalty_alpha) * penalty
        if not np.isfinite(fitness):
            fitness = float("inf")
        return ObjectiveEvaluation(fitness, worst, penalty, int(mask.sum()))
