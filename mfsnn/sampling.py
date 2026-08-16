"""Latin hypercube sampling without a SciPy dependency."""

from pathlib import Path
from typing import Mapping, Tuple

import numpy as np
import pandas as pd


def latin_hypercube_sampling(
    n_samples: int,
    bounds: Mapping[str, Tuple[float, float]],
    seed: int = 42,
) -> pd.DataFrame:
    """Draw an LHS design in the supplied physical bounds.

    Every dimension contains exactly one point in each of the ``n_samples``
    equal-probability intervals. The intervals are independently permuted.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if not bounds:
        raise ValueError("bounds cannot be empty")

    names = list(bounds)
    rng = np.random.default_rng(seed)
    unit_samples = np.empty((n_samples, len(names)), dtype=np.float64)
    for dimension in range(len(names)):
        locations = (np.arange(n_samples) + rng.random(n_samples)) / n_samples
        unit_samples[:, dimension] = locations[rng.permutation(n_samples)]

    physical = np.empty_like(unit_samples)
    for dimension, name in enumerate(names):
        lower, upper = bounds[name]
        if lower >= upper:
            raise ValueError(f"Invalid bounds for {name}: ({lower}, {upper})")
        physical[:, dimension] = lower + unit_samples[:, dimension] * (upper - lower)

    frame = pd.DataFrame(physical, columns=names)
    frame.insert(0, "design_id", np.arange(n_samples, dtype=int))
    return frame

def generate_and_save_design_points(
    n_samples: int,
    bounds: Mapping[str, Tuple[float, float]],
    output_path: Path,
    seed: int = 42,
) -> pd.DataFrame:
    frame = latin_hypercube_sampling(n_samples, bounds, seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame
