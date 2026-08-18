"""Surrogate-assisted antenna optimization without GUI or CST coupling."""

from .candidate import Candidate, build_s11_response
from .objective import S11Objective, S11ObjectiveConfig
from .optimizer import AntennaOptimizer, OptimizationResult, OptimizationSettings
from .pso import PSOConfig, ParticleSwarmOptimizer

__all__ = [
    "AntennaOptimizer",
    "Candidate",
    "OptimizationResult",
    "OptimizationSettings",
    "PSOConfig",
    "ParticleSwarmOptimizer",
    "S11Objective",
    "S11ObjectiveConfig",
    "build_s11_response",
]
