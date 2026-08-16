"""Lightweight LHS implementation for the Windows collector."""

from __future__ import annotations

from typing import Mapping, Tuple

import numpy as np
import pandas as pd


def latin_hypercube_sampling(
    n_samples: int,
    bounds: Mapping[str, Tuple[float, float]],
    seed: int = 42,
) -> pd.DataFrame:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    names = list(bounds)
    rng = np.random.default_rng(seed)
    unit = np.empty((n_samples, len(names)), dtype=np.float64)
    for dimension in range(len(names)):
        positions = (np.arange(n_samples) + rng.random(n_samples)) / n_samples
        unit[:, dimension] = positions[rng.permutation(n_samples)]
    physical = np.empty_like(unit)
    for dimension, name in enumerate(names):
        lower, upper = bounds[name]
        if lower >= upper:
            raise ValueError(f"Invalid bounds for {name}: ({lower}, {upper})")
        physical[:, dimension] = lower + unit[:, dimension] * (upper - lower)
    frame = pd.DataFrame(physical, columns=names)
    frame.insert(0, "design_id", np.arange(n_samples, dtype=int))
    return frame
