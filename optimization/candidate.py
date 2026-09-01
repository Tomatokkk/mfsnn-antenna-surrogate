"""Candidate and S11 response data contracts used across optimization layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd


def build_s11_response(frequency, re_s11, im_s11) -> Dict[str, np.ndarray]:
    """Build a finite complex-S11 response and safely convert it to dB."""
    frequency = np.asarray(frequency, dtype=float).reshape(-1)
    re_s11 = np.asarray(re_s11, dtype=float).reshape(-1)
    im_s11 = np.asarray(im_s11, dtype=float).reshape(-1)
    if not (len(frequency) == len(re_s11) == len(im_s11)) or not len(frequency):
        raise ValueError("frequency, re_s11 and im_s11 must be non-empty equal-length arrays")
    linear = np.hypot(re_s11, im_s11)
    linear = np.nan_to_num(linear, nan=np.inf, posinf=np.inf, neginf=np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        s11_db = 20.0 * np.log10(np.maximum(linear, 1e-12))
    s11_db = np.nan_to_num(s11_db, nan=200.0, posinf=200.0, neginf=-240.0)
    return {
        "frequency": frequency,
        "re_s11": re_s11,
        "im_s11": im_s11,
        "s11_linear": linear,
        "s11_db": s11_db,
    }


def response_frame(response: Mapping, prefix: str = "") -> pd.DataFrame:
    label = f"{prefix}_" if prefix else ""
    return pd.DataFrame(
        {
            "frequency": np.asarray(response["frequency"], dtype=float),
            f"{label}re_s11": np.asarray(response["re_s11"], dtype=float),
            f"{label}im_s11": np.asarray(response["im_s11"], dtype=float),
            f"{label}s11_linear": np.asarray(response["s11_linear"], dtype=float),
            f"{label}s11_db": np.asarray(response["s11_db"], dtype=float),
        }
    )


def maximum_contiguous_bandwidth(
    frequency, s11_db, threshold_db: float = -10.0
) -> tuple[float, list[list[float]]]:
    frequency = np.asarray(frequency, dtype=float)
    values = np.asarray(s11_db, dtype=float)
    mask = np.isfinite(values) & (values <= float(threshold_db))
    ranges: list[list[float]] = []
    start: Optional[int] = None
    for index, matched in enumerate(mask):
        if matched and start is None:
            start = index
        if start is not None and (not matched or index == len(mask) - 1):
            end = index if matched and index == len(mask) - 1 else index - 1
            ranges.append([float(frequency[start]), float(frequency[end])])
            start = None
    widths = [upper - lower for lower, upper in ranges]
    return float(max(widths, default=0.0)), ranges


@dataclass
class Candidate:
    parameters: Dict[str, float]
    fitness: float
    worst_s11_db: float
    penalty: float = 0.0
    response: Optional[Dict[str, np.ndarray]] = field(default=None, repr=False)
    evaluation_index: int = 0
    rank: Optional[int] = None

    def key(self, precision: int = 10) -> tuple:
        return tuple((name, round(float(value), precision)) for name, value in self.parameters.items())

    def to_record(self) -> Dict[str, float]:
        record: Dict[str, float] = {
            "rank": self.rank if self.rank is not None else "",
            **{name: float(value) for name, value in self.parameters.items()},
            "fitness": float(self.fitness),
            "predicted_worst_s11_db": float(self.worst_s11_db),
            "penalty": float(self.penalty),
            "evaluation_index": int(self.evaluation_index),
        }
        return record
