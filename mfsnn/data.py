"""Dataset generation, grouped splitting and standardisation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .simulators import FakeSimulator

INPUT_COLUMNS = ["Rx", "Ry", "Gx", "Gy", "frequency"]
TARGET_COLUMNS = ["ReS11", "ImS11"]


@dataclass
class StandardScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "StandardScaler":
        values = np.asarray(values, dtype=np.float64)
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale = np.where(scale < 1e-12, 1.0, scale)
        return cls(mean=mean.astype(np.float32), scale=scale.astype(np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float32) - self.mean) / self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float32) * self.scale + self.mean

    def state_dict(self) -> Dict[str, list]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}


def generate_fidelity_dataset(
    designs: pd.DataFrame,
    frequencies: np.ndarray,
    simulator: FakeSimulator,
    fidelity: str,
) -> pd.DataFrame:
    """Evaluate all frequency points for every supplied antenna design."""
    rows = []
    simulation = {
        "lf": simulator.simulate_low_fidelity,
        "hf": simulator.simulate_high_fidelity,
    }.get(fidelity.lower())
    if simulation is None:
        raise ValueError("fidelity must be 'lf' or 'hf'")

    for design in designs.itertuples(index=False):
        parameter = {
            "Rx": design.Rx,
            "Ry": design.Ry,
            "Gx": design.Gx,
            "Gy": design.Gy,
            "frequency": frequencies,
        }
        re_s11, im_s11 = simulation(parameter)
        rows.append(
            pd.DataFrame(
                {
                    "design_id": int(design.design_id),
                    "Rx": design.Rx,
                    "Ry": design.Ry,
                    "Gx": design.Gx,
                    "Gy": design.Gy,
                    "frequency": frequencies,
                    "ReS11": re_s11,
                    "ImS11": im_s11,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def save_datasets(
    designs: pd.DataFrame,
    hf_design_ids: Sequence[int],
    frequencies: np.ndarray,
    simulator: FakeSimulator,
    data_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data_dir.mkdir(parents=True, exist_ok=True)
    lf_frame = generate_fidelity_dataset(designs, frequencies, simulator, "lf")
    hf_designs = designs[designs["design_id"].isin(hf_design_ids)].copy()
    hf_frame = generate_fidelity_dataset(hf_designs, frequencies, simulator, "hf")
    lf_frame.to_csv(data_dir / "lf_dataset.csv", index=False)
    hf_frame.to_csv(data_dir / "hf_dataset.csv", index=False)
    return lf_frame, hf_frame


def split_design_ids(
    design_ids: Iterable[int],
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Split by antenna design, preventing frequency-curve leakage."""
    ids = np.unique(np.asarray(list(design_ids), dtype=int))
    rng = np.random.default_rng(seed)
    ids = rng.permutation(ids)
    n_train = max(1, int(len(ids) * train_fraction))
    n_validation = max(1, int(len(ids) * validation_fraction))
    if n_train + n_validation >= len(ids):
        n_validation = 1
        n_train = len(ids) - 2
    return {
        "train": ids[:n_train],
        "validation": ids[n_train : n_train + n_validation],
        "test": ids[n_train + n_validation :],
    }


def select_designs(frame: pd.DataFrame, design_ids: Sequence[int]) -> pd.DataFrame:
    return frame[frame["design_id"].isin(design_ids)].reset_index(drop=True)


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(np.asarray(x, dtype=np.float32)),
        torch.from_numpy(np.asarray(y, dtype=np.float32)),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
    )
