"""Central configuration for the runnable example."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


@dataclass
class ExperimentConfig:
    seed: int = 42
    n_designs: int = 120
    n_hf_designs: int = 40
    n_frequencies: int = 81
    frequency_range_ghz: Tuple[float, float] = (2.0, 6.0)
    design_bounds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "Rx": (5.0, 15.5),
            "Ry": (5.0, 15.5),
            "Gx": (6.0, 11.0),
            "Gy": (6.0, 11.0),
        }
    )
    lf_hidden: Tuple[int, ...] = (64, 64, 32)
    hf_hidden: Tuple[int, ...] = (64, 32)
    batch_size: int = 512
    lf_learning_rate: float = 1e-3
    hf_learning_rate: float = 8e-4
    weight_decay: float = 1e-5
    lf_epochs: int = 300
    hf_epochs: int = 400
    patience: int = 35
    min_delta: float = 1e-6
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    data_dir: Path = Path("data")
    samples_dir: Path = Path("samples")
    output_dir: Path = Path("outputs")

    def validate(self) -> None:
        if self.n_hf_designs > self.n_designs:
            raise ValueError("n_hf_designs cannot exceed n_designs")
        if self.n_hf_designs < 10:
            raise ValueError("At least 10 HF designs are required for train/validation/test splits")
        if self.n_frequencies < 3:
            raise ValueError("At least 3 frequency points are required")
        if self.train_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train_fraction + validation_fraction must be below 1")
