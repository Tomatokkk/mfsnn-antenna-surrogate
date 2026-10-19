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
        if not np.isfinite([self.start_ghz, self.stop_ghz, self.target_s11_db, self.penalty_alpha]).all():
            raise ValueError("S11 objective settings must be finite")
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
        if (frequency.ndim != 1 or s11_db.shape != frequency.shape or len(frequency) < 2
                or not np.isfinite(frequency).all() or not np.isfinite(s11_db).all()
                or np.any(np.diff(frequency) <= 0)
                or frequency[0] > self.config.start_ghz+1e-9
                or frequency[-1] < self.config.stop_ghz-1e-9):
            return ObjectiveEvaluation(float("inf"), float("inf"), float("inf"), 0)
        mask = (
            np.isfinite(frequency)
            & np.isfinite(s11_db)
            & (frequency >= float(self.config.start_ghz) - 1e-12)
            & (frequency <= float(self.config.stop_ghz) + 1e-12)
        )
        if not np.any(mask):
            return ObjectiveEvaluation(float("inf"), float("inf"), float("inf"), 0)
        band_values = np.r_[s11_db[mask], np.interp(
            [self.config.start_ghz, self.config.stop_ghz], frequency, s11_db)]
        # Include missing band endpoints without double-counting those already
        # present in the curve's threshold penalty.
        band_frequency = np.r_[frequency[mask], self.config.start_ghz, self.config.stop_ghz]
        _, unique_indices = np.unique(np.round(band_frequency, 10), return_index=True)
        band_values = band_values[unique_indices]
        worst = float(np.max(band_values))
        excess = np.maximum(band_values - float(self.config.target_s11_db), 0.0)
        penalty = float(np.sum(excess**2))
        if self.config.mode == MINIMIZE_MAXIMUM_S11:
            fitness = worst
        else:
            fitness = worst + float(self.config.penalty_alpha) * penalty
        if not np.isfinite(fitness):
            fitness = float("inf")
        return ObjectiveEvaluation(fitness, worst, penalty, len(band_values))
